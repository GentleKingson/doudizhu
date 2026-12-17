/* Pure C11 smoke test proving libddz_ggml_core.a + ddz_engine.h has ZERO Python dependency. */
#include "ddz_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char** argv) {
    const char* gguf_dir = (argc > 1) ? argv[1] : "runs/release_7tier_v3/gguf_q8_0";

    ddz_engine_opts_t eopts = {1, 4};
    ddz_engine_t* eng = ddz_engine_create_from_dir(gguf_dir, &eopts);
    if (!eng) {
        fprintf(stderr, "[FAIL] ddz_engine_create_from_dir(%s) returned NULL\n", gguf_dir);
        return 1;
    }

    /* Synthetic 2-step prefix: step 0 = INIT, step 1 = acting player 0 with 2 legal actions (Solo 3, PASS) */
    int32_t obs_seq[2 * 3 * 6];
    memset(obs_seq, 0, sizeof(obs_seq));
    for (int p = 0; p < 3; ++p) {
        obs_seq[0 * 18 + p * 6 + 0] = 1; /* INIT */
        obs_seq[1 * 18 + p * 6 + 0] = 2; /* PLAYER 0 */
        obs_seq[1 * 18 + p * 6 + 1] = 5; /* DISCARD_SOLO */
        obs_seq[1 * 18 + p * 6 + 2] = 13; /* RANK 3 */
    }

    float obs_channels[3 * 288];
    memset(obs_channels, 0, sizeof(obs_channels));
    obs_channels[0] = 1.0f; /* 1 card (3) in landlord hand */
    obs_channels[1] = 1.0f; /* 2nd card in landlord hand */

    int32_t avail_tokens[2 * 5] = {
        2, 5, 13, 0, 0,   /* PLAYER 0, SOLO, RANK 3 */
        2, 89, 0, 0, 0,   /* PLAYER 0, PASS */
    };
    float avail_weights[2] = {1.0f, 1.0f};

    for (int tier = 0; tier <= 5; ++tier) {
        ddz_session_opts_t sopts = {1, 0, 0, 20261217ULL};
        ddz_session_t* sess = ddz_session_create(eng, tier, &sopts);
        if (!sess) {
            fprintf(stderr, "[FAIL] ddz_session_create(tier=%d) returned NULL\n", tier);
            ddz_engine_destroy(eng);
            return 2;
        }

        ddz_move_result_t res0, res1, res_stateless;
        float probs_inc[2] = {0.0f, 0.0f};
        float probs_pre[2] = {0.0f, 0.0f};

        int rc0 = ddz_session_step_raw(
            sess, -1, &obs_seq[0], 6, NULL, 0, NULL, NULL, 0, NULL, NULL, &res0
        );
        int rc1 = ddz_session_step_raw(
            sess, 0, &obs_seq[18], 6, obs_channels, 288, avail_tokens, avail_weights, 2,
            NULL, probs_inc, &res1
        );
        int rc2 = ddz_engine_eval_prefix_raw(
            eng, tier, 2, 0, obs_seq, 6, &obs_channels[0], 288, avail_tokens, avail_weights, 2,
            &sopts, NULL, probs_pre, &res_stateless
        );
        if (rc0 != 0 || rc1 != 0 || rc2 != 0) {
            fprintf(stderr, "[FAIL] tier L%d returned rc=(%d,%d,%d)\n", tier, rc0, rc1, rc2);
            ddz_session_destroy(sess);
            ddz_engine_destroy(eng);
            return 3;
        }

        float diff = fabsf(probs_inc[0] - probs_pre[0]);
        if (diff > 1e-5f || fabsf(probs_inc[0] + probs_inc[1] - 1.0f) > 1e-5f) {
            fprintf(stderr, "[FAIL] tier L%d prob mismatch: inc=(%.6f,%.6f) pre=(%.6f,%.6f)\n",
                    tier, probs_inc[0], probs_inc[1], probs_pre[0], probs_pre[1]);
            ddz_session_destroy(sess);
            ddz_engine_destroy(eng);
            return 4;
        }

        printf("[PASS] C11 ABI L%d: chosen=%d prob=%.4f kv_vs_prefix=%.2e elapsed=%.2fms\n",
               tier, res1.chosen_action_idx, res1.chosen_prob, diff, res1.elapsed_ms);
        ddz_session_destroy(sess);
    }

    ddz_engine_destroy(eng);
    printf("[OK] Pure C11 ABI smoke test PASSED for L0..L5 (zero Python dependency)\n");
    return 0;
}
