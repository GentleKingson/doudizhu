#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ddz_engine  ddz_engine_t;
typedef struct ddz_session ddz_session_t;

typedef struct ddz_engine_opts {
    int32_t default_n_threads; /* Default threads for L0-L5 (recommended: 1) */
    int32_t l6_n_threads;      /* Threads for L6 search (recommended: 4) */
} ddz_engine_opts_t;

typedef struct ddz_session_opts {
    int32_t  n_threads;        /* <= 0 uses engine default */
    int32_t  persona;          /* 0=balanced, 1=aggressive, 2=conservative */
    int32_t  max_wall_ms;      /* L6 hard wall-clock budget (<=0 disables) */
    uint64_t rng_seed;         /* RNG seed for L0-L2 bounded_regret sampling */
} ddz_session_opts_t;

typedef struct ddz_move_result {
    int32_t chosen_action_idx; /* Index into current legal action list */
    float   chosen_prob;       /* Post-control probability of chosen action */
    float   top1_prob;         /* Raw policy top-1 probability */
    double  elapsed_ms;        /* Wall-clock time of this act() call */
    int32_t used_omw_guard;    /* 1 if 1-ply one-move-win override triggered */
    int32_t used_search;       /* 1 if L6 search triggered */
    char    action_str[64];    /* Canonical action string (if available) */
} ddz_move_result_t;

/* Engine lifecycle (read-only shared weights, thread-safe across sessions) */
ddz_engine_t* ddz_engine_create_from_dir(const char* gguf_dir, const ddz_engine_opts_t* opts);
void          ddz_engine_destroy(ddz_engine_t* eng);

/* Stateful per-table session (incremental KV-Cache, L0-L5) */
ddz_session_t* ddz_session_create(ddz_engine_t* eng, int32_t tier_id, const ddz_session_opts_t* opts);
void           ddz_session_destroy(ddz_session_t* sess);
void           ddz_session_reset(ddz_session_t* sess);

/* Step incremental KV-Cache with raw step tensors from nanopokerlib/caller.
 * obs_tokens:   [3 * max_obs_tokens] int32
 * obs_channels: [3 * num_channels] float (or NULL if player_id < 0)
 * avail_tokens: [num_actions * 5] int32 (or NULL if player_id < 0)
 * avail_weights:[num_actions] float (or NULL if player_id < 0)
 * out_logits:   optional [num_actions] float buffer (may be NULL)
 * out_probs:    optional [num_actions] float buffer (may be NULL)
 */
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
);

/* Stateless full-prefix fallback (rebuilds prefix from [seq_len, 3, obs_width]). */
int32_t ddz_engine_eval_prefix_raw(
    ddz_engine_t*      eng,
    int32_t            tier_id,
    int32_t            seq_len,
    int32_t            acting_player_id,
    const int32_t*     obs_tokens_seq,   /* [seq_len * 3 * obs_width] */
    int32_t            obs_width,
    const float*       acting_channels,  /* [num_channels] */
    int32_t            num_channels,
    const int32_t*     avail_tokens,     /* [num_actions * 5] */
    const float*       avail_weights,    /* [num_actions] */
    int32_t            num_actions,
    const ddz_session_opts_t* opts,
    float*             out_logits,
    float*             out_probs,
    ddz_move_result_t* out_result
);

#ifdef __cplusplus
}
#endif
