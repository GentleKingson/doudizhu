#!/usr/bin/env python3
"""Heartbeat-protected Stage 3 driver: Re-distill L0-L3 from L4_V2, calibrate L0-L6 on seed=20269999, and run 7x7 RR Elo."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpu_orchestrator as orch

SESSION = "ddz-v2-run"
LOCAL_ROOT = Path("runs/release_7tier_v2")
LOCAL_S3 = LOCAL_ROOT / "stage3"


def ensure_session_ready() -> None:
    chk = orch.remote_bash(
        SESSION,
        "test -f /content/stage2c_out/l4_v2_best.pt && test -f /content/stage2e_out/yomi_v22_best.pt && test -f /content/ckpts/ckpt_26411.pt && echo READY || echo NEED_SYNC",
        check = False,
    )
    if "READY" not in chk.stdout:
        orch.sync_code_to_colab(SESSION)
        orch.setup_remote_tpu_env(SESSION, force = False)
        orch.remote_bash(SESSION, "mkdir -p /content/ckpts /content/stage2c_out /content/stage2d_out /content/stage2e_out /content/stage3_tiers /content/stage3_out /content/tpu_compile_cache")
        uploads = [
            ("runs/drive_stage/base_cuda_26411/checkpoints/ckpt_26411.pt", "/content/ckpts/ckpt_26411.pt"),
            ("runs/release_7tier_v2/stage2c/l4_v2_best.pt", "/content/stage2c_out/l4_v2_best.pt"),
            ("runs/release_7tier_v2/stage2d/policy_landlord_v2.pt", "/content/stage2d_out/policy_landlord_v2.pt"),
            ("runs/release_7tier_v2/stage2d/policy_peasant_v2.pt", "/content/stage2d_out/policy_peasant_v2.pt"),
            ("runs/release_7tier_v2/stage2e/yomi_v22_best.pt", "/content/stage2e_out/yomi_v22_best.pt"),
        ]
        for src, dst in uploads:
            if Path(src).exists():
                orch.colab_upload_file(SESSION, Path(src), dst)
    else:
        orch.remote_bash(SESSION, "mkdir -p /content/stage3_tiers /content/stage3_out /content/tpu_compile_cache")
    print("[Stage3] Session ready.", flush = True)


def build_remote_script() -> str:
    return r"""#!/usr/bin/env bash
set -euo pipefail
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
export OMP_NUM_THREADS=16
export WANDB_DISABLED=true
cd /content/doudizhu
mkdir -p /content/stage3_tiers/l0 /content/stage3_tiers/l1 /content/stage3_tiers/l2 /content/stage3_tiers/l3 /content/stage3_out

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

echo "=== [$(date -u +%FT%TZ)] Stage 3A-0: Distill L0 Novice (0.44 MiB, LL_w=1.3) ==="
python3 -m marvel.distill "${COMMON_DISTILL[@]}" \
  --run-name v2_tier_l0_novice --logging-dir /content/stage3_tiers/l0 --seed 20261220 \
  --total-iterations 90 --checkpoint-interval 15 --max-train-minutes 12 \
  --model.architecture v1.3 --model.history-dim 48 --model.feature-dim 64 \
  --model.decoder-layers 2 --model.decoder-heads 4 --model.state-layers 1 --model.action-layers 1 --model.fuse-layers 1 \
  --model.attention-window 4 --model.discard-channel-mask-mode all \
  --teacher-temp 2.3 --q-gap-beta 0.75 --landlord-loss-weight 1.3 \
  --high-conf-thresh 0.90 --high-conf-weight 2.5 --low-conf-thresh 0.65 --low-conf-weight 0.20 \
  --dagger-start-iteration 15 --dagger-every 2 --greedy-rollout-every 4 \
  --distill-lr 1.5e-3 --distill-min-lr 1.5e-4 --agent-merging-beta 0.94

echo "=== [$(date -u +%FT%TZ)] Stage 3A-1: Distill L1 Beginner (1.01 MiB, LL_w=1.3) ==="
python3 -m marvel.distill "${COMMON_DISTILL[@]}" \
  --run-name v2_tier_l1_beginner --logging-dir /content/stage3_tiers/l1 --seed 20261221 \
  --total-iterations 100 --checkpoint-interval 20 --max-train-minutes 14 \
  --model.architecture v1.3 --model.history-dim 64 --model.feature-dim 96 \
  --model.decoder-layers 2 --model.decoder-heads 4 --model.state-layers 2 --model.action-layers 2 --model.fuse-layers 1 \
  --model.attention-window 8 --model.discard-channel-mask-mode below_2 \
  --teacher-temp 1.8 --q-gap-beta 0.45 --landlord-loss-weight 1.3 \
  --high-conf-thresh 0.88 --high-conf-weight 2.2 --low-conf-thresh 0.65 --low-conf-weight 0.35 \
  --dagger-start-iteration 20 --dagger-every 3 --greedy-rollout-every 3 \
  --distill-lr 1.5e-3 --distill-min-lr 1.5e-4 --agent-merging-beta 0.95

echo "=== [$(date -u +%FT%TZ)] Stage 3A-2: Distill L2 Casual (2.79 MiB, LL_w=1.3) ==="
python3 -m marvel.distill "${COMMON_DISTILL[@]}" \
  --run-name v2_tier_l2_casual --logging-dir /content/stage3_tiers/l2 --seed 20261222 \
  --total-iterations 120 --checkpoint-interval 20 --max-train-minutes 16 \
  --model.architecture v1.3 --model.history-dim 96 --model.feature-dim 160 \
  --model.decoder-layers 3 --model.decoder-heads 4 --model.state-layers 2 --model.action-layers 2 --model.fuse-layers 2 \
  --model.attention-window 20 --model.discard-channel-mask-mode below_j \
  --teacher-temp 1.4 --q-gap-beta 0.25 --landlord-loss-weight 1.3 \
  --high-conf-thresh 0.85 --high-conf-weight 2.0 --low-conf-thresh 0.65 --low-conf-weight 0.50 \
  --dagger-start-iteration 20 --dagger-every 3 --greedy-rollout-every 3 \
  --distill-lr 1.2e-3 --distill-min-lr 1.2e-4 --agent-merging-beta 0.96

echo "=== [$(date -u +%FT%TZ)] Stage 3A-3: Distill L3 Intermediate (7.34 MiB, W=32, LL_w=1.15) ==="
python3 -m marvel.distill "${COMMON_DISTILL[@]}" \
  --run-name v2_tier_l3_intermediate --logging-dir /content/stage3_tiers/l3 --seed 20261223 \
  --total-iterations 140 --checkpoint-interval 20 --max-train-minutes 22 \
  --model.architecture v1.3 --model.history-dim 128 --model.feature-dim 256 \
  --model.decoder-layers 4 --model.decoder-heads 4 --model.state-layers 3 --model.action-layers 2 --model.fuse-layers 2 \
  --model.attention-window 32 --model.discard-channel-mask-mode none \
  --teacher-temp 1.15 --q-gap-beta 0.0 --landlord-loss-weight 1.15 \
  --high-conf-thresh 0.85 --high-conf-weight 1.5 --low-conf-thresh 0.65 --low-conf-weight 0.80 \
  --dagger-start-iteration 25 --dagger-every 4 --greedy-rollout-every 3 \
  --distill-lr 1.0e-3 --distill-min-lr 1.0e-4 --agent-merging-beta 0.97

echo "=== [$(date -u +%FT%TZ)] Stage 3B: Select Optimal Checkpoints per Tier & Calibrate L0-L4 (4096g seed=20269999) ==="
python3 - <<'PY_CAL'
import json, re, shutil, torch
from pathlib import Path
from marvel.device import import_tpu_if_available
import_tpu_if_available()
torch.set_float32_matmul_precision("high")
from marvel.eval.arena import MarvelCheckpointPolicy, UniformLegalPolicy, evaluate_head_to_head
from marvel.policy_controls import PolicyControlConfig

base_ckpt = Path("/content/ckpts/ckpt_26411.pt")
l4_ckpt = Path("/content/stage2c_out/l4_v2_best.pt")
out_dir = Path("/content/stage3_out")
dev = torch.device("tpu")

pol_base = MarvelCheckpointPolicy(name="BASE_26411", checkpoint=base_ckpt, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
pol_rand = UniformLegalPolicy(name="RANDOM_LEGAL")

# Low-tier v2 guardrails (Stage 0): endgame_greedy_self_cards + no_random_bomb_in_sampling + teammate_finish_pass_bias
tier_specs = [
    ("L0", "novice", Path("/content/stage3_tiers/l0/checkpoints"), 0.175, PolicyControlConfig(force_one_move_win=True, sampling_mode="bounded_regret", min_prob_ratio=0.75, top_k=3, action_temp=1.0, endgame_greedy_self_cards=5, no_random_bomb_in_sampling=True, teammate_finish_pass_bias=1.5), 1.0),
    ("L1", "beginner", Path("/content/stage3_tiers/l1/checkpoints"), 0.295, PolicyControlConfig(force_one_move_win=True, sampling_mode="bounded_regret", min_prob_ratio=0.75, top_k=3, action_temp=1.0, endgame_greedy_self_cards=5, no_random_bomb_in_sampling=True, teammate_finish_pass_bias=1.5), 1.0),
    ("L2", "casual", Path("/content/stage3_tiers/l2/checkpoints"), 0.375, PolicyControlConfig(force_one_move_win=True, sampling_mode="bounded_regret", min_prob_ratio=0.75, top_k=3, action_temp=1.0, endgame_greedy_self_cards=4, no_random_bomb_in_sampling=True, teammate_finish_pass_bias=1.0), 1.0),
    ("L3", "intermediate", Path("/content/stage3_tiers/l3/checkpoints"), 0.445, PolicyControlConfig(force_one_move_win=True, sampling_mode="greedy"), 0.0),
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

selected = {}
for tid, fname, cdir, target_wp, ctrl, act_temp in tier_specs:
    ckpts = sorted(cdir.glob("ckpt_*.pt"), key=ckpt_iter)
    if not ckpts:
        raise RuntimeError(f"No checkpoints for {tid} in {cdir}")
    scan = []
    for cp in ckpts:
        pol = MarvelCheckpointPolicy(name=f"{tid}_{cp.stem}", checkpoint=cp, device=dev, action_temp=act_temp, amp_dtype="none", use_compile=True, tpu_matmul_precision="high", policy_controls=ctrl)
        r = evaluate_head_to_head(left_policy=pol, right_policy=pol_base, game_name="doudizhu", num_deals=512, batch_size=256, seed=20267777)
        pol.close()
        wp = float(r.role_avg_win_rate.mean)
        scan.append({"ckpt": str(cp), "iter": ckpt_iter(cp), "dev_wp": round(wp, 5), "dev_ll": round(float(r.as_landlord_win_rate.mean), 5), "dev_pe": round(float(r.as_peasants_win_rate.mean), 5)})
        print(f"[Scan {tid}] {cp.name}: dev_WP={wp*100:.2f}% (LL={r.as_landlord_win_rate.mean*100:.1f}%, PE={r.as_peasants_win_rate.mean*100:.1f}%)", flush=True)

    best_entry = min(scan, key=lambda x: abs(x["dev_wp"] - target_wp))
    best_cp = Path(best_entry["ckpt"])
    dst_full = out_dir / f"{fname}_full.pt"
    shutil.copy2(str(best_cp), str(dst_full))

    # Full 4096g unseen confirm vs BASE_26411 + 2048g vs RandomLegal (for L0/L1)
    pol_b = MarvelCheckpointPolicy(name=tid, checkpoint=dst_full, device=dev, action_temp=act_temp, amp_dtype="none", use_compile=True, tpu_matmul_precision="high", policy_controls=ctrl)
    r_base = evaluate_head_to_head(left_policy=pol_b, right_policy=pol_base, game_name="doudizhu", num_deals=2048, batch_size=256, seed=20269999)
    r_rand = None
    if tid in ("L0", "L1"):
        r_rand = evaluate_head_to_head(left_policy=pol_b, right_policy=pol_rand, game_name="doudizhu", num_deals=1024, batch_size=256, seed=20269999)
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
    print(f"[Confirm {tid} 4096g] iter={best_entry['iter']} WP={r_base.role_avg_win_rate.mean*100:.2f}%±{r_base.role_avg_win_rate.ci95*100:.2f}% ADP={r_base.role_avg_avg_gain.mean:+.4f} LL={r_base.as_landlord_win_rate.mean*100:.2f}% PE={r_base.as_peasants_win_rate.mean*100:.2f}%", flush=True)

# Confirm L4_V2 single weight (4096g seed=20269999)
pol_l4 = MarvelCheckpointPolicy(name="L4_V2", checkpoint=l4_ckpt, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high", policy_controls=PolicyControlConfig(force_one_move_win=True, sampling_mode="greedy"))
r_l4 = evaluate_head_to_head(left_policy=pol_l4, right_policy=pol_base, game_name="doudizhu", num_deals=2048, batch_size=256, seed=20269999)
pol_l4.close()
pol_base.close()

selected["L4"] = {
    "filename": "policy.pt",
    "policy_controls": PolicyControlConfig(force_one_move_win=True, sampling_mode="greedy").to_dict(),
    "vs_base_4096g": pack_h2h(r_l4),
}
print(f"[Confirm L4 4096g] WP={r_l4.role_avg_win_rate.mean*100:.2f}%±{r_l4.role_avg_win_rate.ci95*100:.2f}% ADP={r_l4.role_avg_avg_gain.mean:+.4f}", flush=True)
(out_dir / "stage3_l0_l4_calibration.json").write_text(json.dumps(selected, indent=2) + "\n")
PY_CAL

echo "=== [$(date -u +%FT%TZ)] Stage 3C: Calibrate L5 (T2-opt B=8) & L6 (D4-opt B=16 eg<=22) on seed=20269999 (2048g) ==="
python3 scripts/eval_kagami_vs_marvel.py \
  --policy-checkpoint "${TEACHER}" --belief-checkpoint "${YOMI}" --opponent-checkpoint "${BASE}" \
  --device tpu --num-deals 1024 --batch-size 64 --seed 20269999 \
  --routine hybrid --hybrid-midgame-routine rollout-crn \
  --search-budget 8 --search-beta 2.5 --trigger-top1-thresh 0.65 --trigger-margin-thresh 0.18 \
  --max-actions 4 --force-one-move-win --no-endgame-critic-fallback \
  --endgame-cards-thresh 20 --endgame-min-player-cards 0 --endgame-trigger-top1-thresh 1.0 \
  --endgame-budget 8 --endgame-beta 2.0 --endgame-max-nodes 150000 --endgame-threads 16 \
  --yomi-batch-max-particles 256 \
  --output-json /content/stage3_out/stage3_l5_2048g.json

python3 scripts/eval_kagami_vs_marvel.py \
  --policy-checkpoint "${TEACHER}" --belief-checkpoint "${YOMI}" --opponent-checkpoint "${BASE}" \
  --device tpu --num-deals 1024 --batch-size 64 --seed 20269999 \
  --routine hybrid --hybrid-midgame-routine rollout-crn \
  --search-budget 16 --search-beta 2.5 --trigger-top1-thresh 0.72 \
  --max-actions 4 --force-one-move-win --no-endgame-critic-fallback \
  --endgame-cards-thresh 22 --endgame-min-player-cards 0 --endgame-trigger-top1-thresh 1.0 \
  --endgame-budget 16 --endgame-beta 2.0 --endgame-max-nodes 150000 --endgame-threads 16 \
  --yomi-batch-max-particles 256 \
  --output-json /content/stage3_out/stage3_l6_2048g.json

echo "=== [$(date -u +%FT%TZ)] Stage 3D: Pure-Policy 6-Way Round-Robin Elo Matrix (L0-L4 + BASE_26411) ==="
python3 scripts/eval_7tier_roundrobin.py \
  --device tpu --num-deals 512 --batch-size 256 --seed 20269999 --with-v2-low-tier-guardrails \
  --l0 /content/stage3_out/novice_full.pt \
  --l1 /content/stage3_out/beginner_full.pt \
  --l2 /content/stage3_out/casual_full.pt \
  --l3 /content/stage3_out/intermediate_full.pt \
  --l4 "${TEACHER}" \
  --base "${BASE}" \
  --output-json /content/stage3_out/stage3_rr_elo.json

echo "STAGE3_ALL_DONE" > /content/stage3_out/DONE.flag
echo "=== [$(date -u +%FT%TZ)] STAGE3_ALL_DONE ==="
"""


def main() -> None:
    LOCAL_S3.mkdir(parents = True, exist_ok = True)
    ensure_session_ready()
    script_text = build_remote_script()
    orch.remote_exec_py(
        SESSION,
        f"from pathlib import Path; Path('/content/run_stage3.sh').write_text({script_text!r}, encoding='utf-8')",
    )
    proc = orch.remote_exec_py(
        SESSION,
        (
            "import os, subprocess\n"
            "from pathlib import Path\n"
            "Path('/content/stage3_out/DONE.flag').unlink(missing_ok=True)\n"
            "os.chmod('/content/run_stage3.sh', 0o755)\n"
            "logf = open('/content/stage3.log', 'wb')\n"
            "p = subprocess.Popen(['bash', '/content/run_stage3.sh'], stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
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
            done_flag=0; [ -f /content/stage3_out/DONE.flag ] && done_flag=1 || true
            alive=$(ps -ef | grep -E "run_stage3|marvel.distill|eval_kagami|eval_7tier|PY_CAL" | grep -v grep | wc -l || true)
            echo "DONE=${done_flag} ALIVE=${alive}"
            echo "---LOG---"
            tail -n 6 /content/stage3.log 2>/dev/null || true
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
            f"[S3 Heartbeat #{poll_idx} {time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"done={done_flag} alive={alive}",
            flush = True,
        )
        for l in log_tail[-3:]:
            print("  |", l, flush = True)

        if done_flag:
            break
        if alive == 0:
            full_tail = orch.remote_bash(SESSION, "tail -n 60 /content/stage3.log", check = False)
            print("[ERROR] Remote Stage 3 exited without DONE.flag:\n" + full_tail.stdout, flush = True)
            sys.exit(1)

    for rpath, lpath in [
        ("/content/stage3_out/novice_full.pt", LOCAL_S3 / "novice_full.pt"),
        ("/content/stage3_out/beginner_full.pt", LOCAL_S3 / "beginner_full.pt"),
        ("/content/stage3_out/casual_full.pt", LOCAL_S3 / "casual_full.pt"),
        ("/content/stage3_out/intermediate_full.pt", LOCAL_S3 / "intermediate_full.pt"),
        ("/content/stage3_out/stage3_l0_l4_calibration.json", LOCAL_S3 / "stage3_l0_l4_calibration.json"),
        ("/content/stage3_out/stage3_l5_2048g.json", LOCAL_S3 / "stage3_l5_2048g.json"),
        ("/content/stage3_out/stage3_l6_2048g.json", LOCAL_S3 / "stage3_l6_2048g.json"),
        ("/content/stage3_out/stage3_rr_elo.json", LOCAL_S3 / "stage3_rr_elo.json"),
        ("/content/stage3.log", LOCAL_S3 / "stage3.log"),
    ]:
        try:
            orch.colab_download_file(SESSION, rpath, lpath)
        except Exception as exc:
            print(f"[Warn] Failed downloading {rpath}: {exc}", flush = True)
    print("[Stage3] COMPLETE.", flush = True)


if __name__ == "__main__":
    main()
