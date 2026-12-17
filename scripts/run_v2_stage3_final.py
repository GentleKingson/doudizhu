#!/usr/bin/env python3
"""Final cloud step: evaluate L6_opt (B=16 margin=0.25 eg<=21) + 6-way RR Elo + download all Stage 3 artifacts."""

from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpu_orchestrator as orch

SESSION = "ddz-v2-run"
LOCAL_S3 = Path("runs/release_7tier_v2/stage3")


def build_remote_script() -> str:
    return r"""#!/usr/bin/env bash
set -euo pipefail
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
export OMP_NUM_THREADS=16
export WANDB_DISABLED=true
cd /content/doudizhu

TEACHER=/content/stage2c_out/l4_v2_best.pt
YOMI=/content/stage2e_out/yomi_v22_best.pt
BASE=/content/ckpts/ckpt_26411.pt

echo "=== [$(date -u +%FT%TZ)] Final 3D-1: 6-Way Round-Robin Elo (L0-L4 + BASE_26411, 15 pairs x 1024g = 15,360g) ==="
python3 scripts/eval_7tier_roundrobin.py \
  --device tpu --num-deals 512 --batch-size 256 --seed 20269999 --anchor-name BASE_26411 \
  --spec 'L0=/content/stage3_out/novice_full.pt|{"force_one_move_win":true,"sampling_mode":"bounded_regret","min_prob_ratio":0.75,"top_k":3,"action_temp":1.0,"endgame_greedy_self_cards":5,"no_random_bomb_in_sampling":true,"teammate_finish_pass_bias":1.5}' \
  --spec 'L1=/content/stage3_out/beginner_full.pt|{"force_one_move_win":true,"sampling_mode":"bounded_regret","min_prob_ratio":0.75,"top_k":3,"action_temp":1.0,"endgame_greedy_self_cards":5,"no_random_bomb_in_sampling":true,"teammate_finish_pass_bias":1.5}' \
  --spec 'L2=/content/stage3_out/casual_full.pt|{"force_one_move_win":true,"sampling_mode":"bounded_regret","min_prob_ratio":0.75,"top_k":3,"action_temp":1.0,"endgame_greedy_self_cards":4,"no_random_bomb_in_sampling":true,"teammate_finish_pass_bias":1.0}' \
  --spec 'L3=/content/stage3_out/intermediate_full.pt|{"force_one_move_win":true,"sampling_mode":"greedy"}' \
  --spec "L4=${TEACHER}|{\"force_one_move_win\":true,\"sampling_mode\":\"greedy\"}" \
  --spec "BASE_26411=${BASE}|{\"force_one_move_win\":false,\"sampling_mode\":\"greedy\"}" \
  --output-json /content/stage3_out/stage3_rr_elo.json

echo "=== [$(date -u +%FT%TZ)] Final 3D-2: Calibrate L6_opt (B=16 margin=0.25 + eg<=21 B=16 nodes=250k, 2048g seed=20269999) ==="
python3 scripts/eval_kagami_vs_marvel.py \
  --policy-checkpoint "${TEACHER}" --belief-checkpoint "${YOMI}" --opponent-checkpoint "${BASE}" \
  --device tpu --num-deals 1024 --batch-size 64 --seed 20269999 \
  --routine hybrid --hybrid-midgame-routine rollout-crn \
  --search-budget 16 --search-beta 2.5 --trigger-top1-thresh 0.72 --trigger-margin-thresh 0.25 \
  --max-actions 4 --force-one-move-win --no-endgame-critic-fallback \
  --endgame-cards-thresh 21 --endgame-min-player-cards 0 --endgame-trigger-top1-thresh 1.0 \
  --endgame-budget 16 --endgame-beta 2.0 --endgame-max-nodes 250000 --endgame-threads 16 \
  --yomi-batch-max-particles 256 \
  --output-json /content/stage3_out/stage3_l6_opt_2048g.json

echo "FINAL_CLOUD_DONE" > /content/stage3_out/FINAL_DONE.flag
echo "=== [$(date -u +%FT%TZ)] FINAL_CLOUD_DONE ==="
"""


def main() -> None:
    LOCAL_S3.mkdir(parents = True, exist_ok = True)
    script_text = build_remote_script()
    orch.remote_exec_py(
        SESSION,
        f"from pathlib import Path; Path('/content/run_stage3_final.sh').write_text({script_text!r}, encoding='utf-8')",
    )
    proc = orch.remote_exec_py(
        SESSION,
        (
            "import os, subprocess\n"
            "from pathlib import Path\n"
            "Path('/content/stage3_out/FINAL_DONE.flag').unlink(missing_ok=True)\n"
            "os.chmod('/content/run_stage3_final.sh', 0o755)\n"
            "logf = open('/content/stage3_final.log', 'wb')\n"
            "p = subprocess.Popen(['bash', '/content/run_stage3_final.sh'], stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
            "logf.close()\n"
            "print(f'STARTED_PID={p.pid}', flush=True)\n"
        ),
    )
    print(proc.stdout.strip(), flush = True)

    poll_idx = 0
    while True:
        time.sleep(180)
        poll_idx += 1
        st = orch.remote_bash(
            SESSION,
            """
            done_flag=0; [ -f /content/stage3_out/FINAL_DONE.flag ] && done_flag=1 || true
            alive=$(ps -ef | grep -E "run_stage3_final|eval_kagami|eval_7tier" | grep -v grep | wc -l || true)
            echo "DONE=${done_flag} ALIVE=${alive}"
            echo "---LOG---"
            tail -n 6 /content/stage3_final.log 2>/dev/null || true
            """,
            check = False,
            timeout = 120,
        )
        done_flag = False
        alive = 0
        in_log = False
        log_tail: list[str] = []
        for ln in st.stdout.splitlines():
            if ln.startswith("DONE="):
                for part in ln.split():
                    if part.startswith("DONE="):
                        done_flag = part.endswith("1")
                    elif part.startswith("ALIVE="):
                        alive = int(part.split("=", 1)[1])
            elif ln == "---LOG---":
                in_log = True
            elif in_log:
                log_tail.append(ln)

        print(
            f"[S3F Heartbeat #{poll_idx} {time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"done={done_flag} alive={alive}",
            flush = True,
        )
        for l in log_tail[-3:]:
            print("  |", l, flush = True)

        if done_flag:
            break
        if alive == 0:
            full_tail = orch.remote_bash(SESSION, "tail -n 60 /content/stage3_final.log", check = False)
            print("[ERROR] Remote Stage 3 Final exited without FINAL_DONE.flag:\n" + full_tail.stdout, flush = True)
            sys.exit(1)

    for rpath, lpath in [
        ("/content/stage3_out/novice_full.pt", LOCAL_S3 / "novice_full.pt"),
        ("/content/stage3_out/beginner_full.pt", LOCAL_S3 / "beginner_full.pt"),
        ("/content/stage3_out/casual_full.pt", LOCAL_S3 / "casual_full.pt"),
        ("/content/stage3_out/intermediate_full.pt", LOCAL_S3 / "intermediate_full.pt"),
        ("/content/stage3_out/stage3_l0_l4_calibration.json", LOCAL_S3 / "stage3_l0_l4_calibration.json"),
        ("/content/stage3_out/stage3_l6_opt_2048g.json", LOCAL_S3 / "stage3_l6_opt_2048g.json"),
        ("/content/stage3_out/stage3_rr_elo.json", LOCAL_S3 / "stage3_rr_elo.json"),
        ("/content/stage3_final.log", LOCAL_S3 / "stage3_final.log"),
    ]:
        try:
            orch.colab_download_file(SESSION, rpath, lpath)
        except Exception as exc:
            print(f"[Warn] Failed downloading {rpath}: {exc}", flush = True)
    print("[Stage3 Final] COMPLETE.", flush = True)


if __name__ == "__main__":
    main()
