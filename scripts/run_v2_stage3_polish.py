#!/usr/bin/env python3
"""Heartbeat-protected Stage 3 Polish: recalibrate L1-L3 bands, refine L6_opt, and run 6-way RR Elo."""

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
mkdir -p /content/stage3_tiers/l1_p /content/stage3_tiers/l2_p /content/stage3_tiers/l3_p /content/stage3_out

TEACHER=/content/stage2c_out/l4_v2_best.pt
YOMI=/content/stage2e_out/yomi_v22_best.pt
BASE=/content/ckpts/ckpt_26411.pt

COMMON_DISTILL=(
  --teacher-checkpoint "${TEACHER}"
  --game-name doudizhu
  --device tpu
  --amp-dtype bf16
  --optimizer.muon-cast-dtype bf16
  --use-compile
  --collect-batch-size 1024
  --rollout-batch-size 512
  --mini-batches 2
  --grad-accum-steps 4
  --action-encoder-mode vocab
  --use-sparse-encoding False
  --distill-epochs 2
  --critic-loss-weight 0
  --max-checkpoints-to-keep 0
  --correct-teacher-one-move-win
  --endgame-finish-boost 4.0
)

echo "=== [$(date -u +%FT%TZ)] Polish L1 Beginner (180 iters, temp=1.35, LL_w=1.25) ==="
python3 -m marvel.distill "${COMMON_DISTILL[@]}" \
  --run-name v2p_tier_l1 --logging-dir /content/stage3_tiers/l1_p --seed 20261231 \
  --total-iterations 180 --checkpoint-interval 30 --max-train-minutes 15 \
  --model.architecture v1.3 --model.history-dim 64 --model.feature-dim 96 \
  --model.decoder-layers 2 --model.decoder-heads 4 --model.state-layers 2 --model.action-layers 2 --model.fuse-layers 1 \
  --model.attention-window 8 --model.discard-channel-mask-mode below_2 \
  --teacher-temp 1.35 --q-gap-beta 0.25 --landlord-loss-weight 1.25 \
  --high-conf-thresh 0.88 --high-conf-weight 2.0 --low-conf-thresh 0.65 --low-conf-weight 0.50 \
  --dagger-start-iteration 25 --dagger-every 3 --greedy-rollout-every 3 \
  --distill-lr 1.8e-3 --distill-min-lr 1.8e-4 --agent-merging-beta 0.96

echo "=== [$(date -u +%FT%TZ)] Polish L2 Casual (200 iters, temp=1.0, LL_w=1.20) ==="
python3 -m marvel.distill "${COMMON_DISTILL[@]}" \
  --run-name v2p_tier_l2 --logging-dir /content/stage3_tiers/l2_p --seed 20261232 \
  --total-iterations 200 --checkpoint-interval 40 --max-train-minutes 16 \
  --model.architecture v1.3 --model.history-dim 96 --model.feature-dim 160 \
  --model.decoder-layers 3 --model.decoder-heads 4 --model.state-layers 2 --model.action-layers 2 --model.fuse-layers 2 \
  --model.attention-window 20 --model.discard-channel-mask-mode below_j \
  --teacher-temp 1.0 --q-gap-beta 0.0 --landlord-loss-weight 1.20 \
  --high-conf-thresh 0.85 --high-conf-weight 1.5 --low-conf-thresh 0.65 --low-conf-weight 0.80 \
  --dagger-start-iteration 25 --dagger-every 3 --greedy-rollout-every 3 \
  --distill-lr 1.5e-3 --distill-min-lr 1.5e-4 --agent-merging-beta 0.96

echo "=== [$(date -u +%FT%TZ)] Polish L3 Intermediate (220 iters, temp=1.0, W=32, LL_w=1.10) ==="
python3 -m marvel.distill "${COMMON_DISTILL[@]}" \
  --run-name v2p_tier_l3 --logging-dir /content/stage3_tiers/l3_p --seed 20261233 \
  --total-iterations 220 --checkpoint-interval 40 --max-train-minutes 20 \
  --model.architecture v1.3 --model.history-dim 128 --model.feature-dim 256 \
  --model.decoder-layers 4 --model.decoder-heads 4 --model.state-layers 3 --model.action-layers 2 --model.fuse-layers 2 \
  --model.attention-window 32 --model.discard-channel-mask-mode none \
  --teacher-temp 1.0 --q-gap-beta 0.0 --landlord-loss-weight 1.10 \
  --high-conf-thresh 0.85 --high-conf-weight 1.2 --low-conf-thresh 0.65 --low-conf-weight 1.0 \
  --dagger-start-iteration 30 --dagger-every 4 --greedy-rollout-every 3 \
  --distill-lr 1.2e-3 --distill-min-lr 1.2e-4 --agent-merging-beta 0.97

echo "=== [$(date -u +%FT%TZ)] Polish Select & Confirm L1-L3 (4096g seed=20269999) ==="
python3 - <<'PY_CAL'
import json, re, shutil, torch
from pathlib import Path
from marvel.device import import_tpu_if_available
import_tpu_if_available()
torch.set_float32_matmul_precision("high")
from marvel.eval.arena import MarvelCheckpointPolicy, UniformLegalPolicy, evaluate_head_to_head
from marvel.policy_controls import PolicyControlConfig

base_ckpt = Path("/content/ckpts/ckpt_26411.pt")
out_dir = Path("/content/stage3_out")
cal_path = out_dir / "stage3_l0_l4_calibration.json"
selected = json.loads(cal_path.read_text())
dev = torch.device("tpu")

pol_base = MarvelCheckpointPolicy(name="BASE_26411", checkpoint=base_ckpt, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
pol_rand = UniformLegalPolicy(name="RANDOM_LEGAL")

tier_specs = [
    ("L1", "beginner", Path("/content/stage3_tiers/l1_p/checkpoints"), 0.295, PolicyControlConfig(force_one_move_win=True, sampling_mode="bounded_regret", min_prob_ratio=0.75, top_k=3, action_temp=1.0, endgame_greedy_self_cards=5, no_random_bomb_in_sampling=True, teammate_finish_pass_bias=1.5), 1.0),
    ("L2", "casual", Path("/content/stage3_tiers/l2_p/checkpoints"), 0.375, PolicyControlConfig(force_one_move_win=True, sampling_mode="bounded_regret", min_prob_ratio=0.75, top_k=3, action_temp=1.0, endgame_greedy_self_cards=4, no_random_bomb_in_sampling=True, teammate_finish_pass_bias=1.0), 1.0),
    ("L3", "intermediate", Path("/content/stage3_tiers/l3_p/checkpoints"), 0.445, PolicyControlConfig(force_one_move_win=True, sampling_mode="greedy"), 0.0),
]

def ckpt_iter(p: Path) -> int:
    m = re.search(r"(\d+)", p.stem)
    return int(m.group(1)) if m else -1

def pack_h2h(res):
    tel = getattr(res, "telemetry", None) or {}
    return {
        "num_games": int(2 * res.num_deals),
        "seed": int(res.seed),
        "role_avg_wp": round(float(res.role_avg_win_rate.mean), 5),
        "role_avg_wp_ci95": round(float(res.role_avg_win_rate.ci95), 5),
        "role_avg_adp": round(float(res.role_avg_avg_gain.mean), 5),
        "role_avg_adp_ci95": round(float(res.role_avg_avg_gain.ci95), 5),
        "landlord_wp": round(float(res.as_landlord_win_rate.mean), 5),
        "landlord_adp": round(float(res.as_landlord_avg_gain.mean), 5),
        "peasants_wp": round(float(res.as_peasants_win_rate.mean), 5),
        "peasants_adp": round(float(res.as_peasants_avg_gain.mean), 5),
        "bomb_game_rate": round(float(tel.get("bomb_game_rate", 0.0)), 5),
        "one_move_win_rate": round(float(tel.get("left_one_move_win_rate", 1.0)), 5),
        "one_move_win_hits": int(tel.get("left_omw_nontrivial_hits", 0)),
        "one_move_win_opps": int(tel.get("left_omw_nontrivial_opps", 0)),
    }

for tid, fname, cdir, target_wp, ctrl, act_temp in tier_specs:
    ckpts = sorted(cdir.glob("ckpt_*.pt"), key=ckpt_iter)
    scan = []
    for cp in ckpts:
        pol = MarvelCheckpointPolicy(name=f"{tid}_{cp.stem}", checkpoint=cp, device=dev, action_temp=act_temp, amp_dtype="none", use_compile=True, tpu_matmul_precision="high", policy_controls=ctrl)
        r = evaluate_head_to_head(left_policy=pol, right_policy=pol_base, game_name="doudizhu", num_deals=512, batch_size=256, seed=20267777)
        pol.close()
        wp = float(r.role_avg_win_rate.mean)
        scan.append({"ckpt": str(cp), "iter": ckpt_iter(cp), "dev_wp": round(wp, 5), "dev_ll": round(float(r.as_landlord_win_rate.mean), 5), "dev_pe": round(float(r.as_peasants_win_rate.mean), 5)})
        print(f"[Polish Scan {tid}] {cp.name}: dev_WP={wp*100:.2f}% (LL={r.as_landlord_win_rate.mean*100:.1f}%, PE={r.as_peasants_win_rate.mean*100:.1f}%)", flush=True)

    best_entry = min(scan, key=lambda x: abs(x["dev_wp"] - target_wp))
    best_cp = Path(best_entry["ckpt"])
    dst_full = out_dir / f"{fname}_full.pt"
    shutil.copy2(str(best_cp), str(dst_full))

    pol_b = MarvelCheckpointPolicy(name=tid, checkpoint=dst_full, device=dev, action_temp=act_temp, amp_dtype="none", use_compile=True, tpu_matmul_precision="high", policy_controls=ctrl)
    r_base = evaluate_head_to_head(left_policy=pol_b, right_policy=pol_base, game_name="doudizhu", num_deals=2048, batch_size=256, seed=20269999)
    r_rand = evaluate_head_to_head(left_policy=pol_b, right_policy=pol_rand, game_name="doudizhu", num_deals=1024, batch_size=256, seed=20269999) if tid == "L1" else None
    pol_b.close()
    selected[tid] = {
        "filename": f"{fname}.pt",
        "selected_iter": best_entry["iter"],
        "target_wp": target_wp,
        "policy_controls": ctrl.to_dict(),
        "dev_scan": scan,
        "vs_base_4096g": pack_h2h(r_base),
        "vs_random_2048g": pack_h2h(r_rand) if r_rand is not None else None,
    }
    print(f"[Polish Confirm {tid} 4096g] iter={best_entry['iter']} WP={r_base.role_avg_win_rate.mean*100:.2f}%±{r_base.role_avg_win_rate.ci95*100:.2f}% ADP={r_base.role_avg_avg_gain.mean:+.4f} LL={r_base.as_landlord_win_rate.mean*100:.2f}% PE={r_base.as_peasants_win_rate.mean*100:.2f}%", flush=True)

pol_base.close()
cal_path.write_text(json.dumps(selected, indent=2) + "\n")
PY_CAL

echo "=== [$(date -u +%FT%TZ)] Polish L6_opt (B=16 margin=0.25 + eg<=21 B=24 nodes=250k, 2048g seed=20269999) ==="
python3 scripts/eval_kagami_vs_marvel.py \
  --policy-checkpoint "${TEACHER}" --belief-checkpoint "${YOMI}" --opponent-checkpoint "${BASE}" \
  --device tpu --num-deals 1024 --batch-size 64 --seed 20269999 \
  --routine hybrid --hybrid-midgame-routine rollout-crn \
  --search-budget 16 --search-beta 2.5 --trigger-top1-thresh 0.72 --trigger-margin-thresh 0.25 \
  --max-actions 4 --force-one-move-win --no-endgame-critic-fallback \
  --endgame-cards-thresh 21 --endgame-min-player-cards 0 --endgame-trigger-top1-thresh 1.0 \
  --endgame-budget 24 --endgame-beta 2.0 --endgame-max-nodes 250000 --endgame-threads 16 \
  --yomi-batch-max-particles 256 \
  --output-json /content/stage3_out/stage3_l6_opt_2048g.json

echo "=== [$(date -u +%FT%TZ)] Polish Stage 3D: 6-Way Round-Robin Elo (15 pairs x 1024g = 15,360g) ==="
python3 scripts/eval_7tier_roundrobin.py \
  --device tpu --num-deals 512 --batch-size 256 --seed 20269999 --anchor-name BASE_26411 \
  --spec 'L0=/content/stage3_out/novice_full.pt|{"force_one_move_win":true,"sampling_mode":"bounded_regret","min_prob_ratio":0.75,"top_k":3,"action_temp":1.0,"endgame_greedy_self_cards":5,"no_random_bomb_in_sampling":true,"teammate_finish_pass_bias":1.5}' \
  --spec 'L1=/content/stage3_out/beginner_full.pt|{"force_one_move_win":true,"sampling_mode":"bounded_regret","min_prob_ratio":0.75,"top_k":3,"action_temp":1.0,"endgame_greedy_self_cards":5,"no_random_bomb_in_sampling":true,"teammate_finish_pass_bias":1.5}' \
  --spec 'L2=/content/stage3_out/casual_full.pt|{"force_one_move_win":true,"sampling_mode":"bounded_regret","min_prob_ratio":0.75,"top_k":3,"action_temp":1.0,"endgame_greedy_self_cards":4,"no_random_bomb_in_sampling":true,"teammate_finish_pass_bias":1.0}' \
  --spec 'L3=/content/stage3_out/intermediate_full.pt|{"force_one_move_win":true,"sampling_mode":"greedy"}' \
  --spec "L4=${TEACHER}|{\"force_one_move_win\":true,\"sampling_mode\":\"greedy\"}" \
  --spec "BASE_26411=${BASE}|{\"force_one_move_win\":false,\"sampling_mode\":\"greedy\"}" \
  --output-json /content/stage3_out/stage3_rr_elo.json

echo "STAGE3_POLISH_DONE" > /content/stage3_out/POLISH_DONE.flag
echo "=== [$(date -u +%FT%TZ)] STAGE3_POLISH_DONE ==="
"""


def main() -> None:
    LOCAL_S3.mkdir(parents = True, exist_ok = True)
    script_text = build_remote_script()
    orch.remote_exec_py(
        SESSION,
        f"from pathlib import Path; Path('/content/run_stage3_polish.sh').write_text({script_text!r}, encoding='utf-8')",
    )
    proc = orch.remote_exec_py(
        SESSION,
        (
            "import os, subprocess\n"
            "from pathlib import Path\n"
            "Path('/content/stage3_out/POLISH_DONE.flag').unlink(missing_ok=True)\n"
            "os.chmod('/content/run_stage3_polish.sh', 0o755)\n"
            "logf = open('/content/stage3_polish.log', 'wb')\n"
            "p = subprocess.Popen(['bash', '/content/run_stage3_polish.sh'], stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
            "logf.close()\n"
            "print(f'STARTED_PID={p.pid}', flush=True)\n"
        ),
    )
    print(proc.stdout.strip(), flush = True)

    poll_idx = 0
    while True:
        time.sleep(240)
        poll_idx += 1
        st = orch.remote_bash(
            SESSION,
            """
            done_flag=0; [ -f /content/stage3_out/POLISH_DONE.flag ] && done_flag=1 || true
            alive=$(ps -ef | grep -E "run_stage3_polish|marvel.distill|eval_kagami|eval_7tier|PY_CAL" | grep -v grep | wc -l || true)
            echo "DONE=${done_flag} ALIVE=${alive}"
            echo "---LOG---"
            tail -n 6 /content/stage3_polish.log 2>/dev/null || true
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
            f"[S3P Heartbeat #{poll_idx} {time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"done={done_flag} alive={alive}",
            flush = True,
        )
        for l in log_tail[-3:]:
            print("  |", l, flush = True)

        if done_flag:
            break
        if alive == 0:
            full_tail = orch.remote_bash(SESSION, "tail -n 60 /content/stage3_polish.log", check = False)
            print("[ERROR] Remote Stage 3 Polish exited without POLISH_DONE.flag:\n" + full_tail.stdout, flush = True)
            sys.exit(1)

    for rpath, lpath in [
        ("/content/stage3_out/novice_full.pt", LOCAL_S3 / "novice_full.pt"),
        ("/content/stage3_out/beginner_full.pt", LOCAL_S3 / "beginner_full.pt"),
        ("/content/stage3_out/casual_full.pt", LOCAL_S3 / "casual_full.pt"),
        ("/content/stage3_out/intermediate_full.pt", LOCAL_S3 / "intermediate_full.pt"),
        ("/content/stage3_out/stage3_l0_l4_calibration.json", LOCAL_S3 / "stage3_l0_l4_calibration.json"),
        ("/content/stage3_out/stage3_l6_opt_2048g.json", LOCAL_S3 / "stage3_l6_opt_2048g.json"),
        ("/content/stage3_out/stage3_rr_elo.json", LOCAL_S3 / "stage3_rr_elo.json"),
        ("/content/stage3_polish.log", LOCAL_S3 / "stage3_polish.log"),
    ]:
        try:
            orch.colab_download_file(SESSION, rpath, lpath)
        except Exception as exc:
            print(f"[Warn] Failed downloading {rpath}: {exc}", flush = True)
    print("[Stage3 Polish] COMPLETE.", flush = True)


if __name__ == "__main__":
    main()
