#!/usr/bin/env python3
"""Heartbeat-protected Stage 2D driver: Dual-Role Specialization (Landlord + Peasant) + 10240g Confirm Gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpu_orchestrator as orch

SESSION = "ddz-v2-run"
LOCAL_ROOT = Path("runs/release_7tier_v2")
LOCAL_S2D = LOCAL_ROOT / "stage2d"


def ensure_session_ready() -> None:
    chk = orch.remote_bash(
        SESSION,
        "test -f /content/stage2c_out/l4_v2_best.pt && test -f /content/ckpts/ckpt_26411.pt && echo READY || echo NEED_SYNC",
        check = False,
    )
    if "READY" not in chk.stdout:
        orch.sync_code_to_colab(SESSION)
        orch.setup_remote_tpu_env(SESSION, force = False)
        orch.remote_bash(
            SESSION,
            "mkdir -p /content/ckpts /content/stage2c_out /content/stage2d_ll /content/stage2d_pe /content/stage2d_out /content/tpu_compile_cache",
        )
        for src, dst in [
            ("runs/drive_stage/base_cuda_26411/checkpoints/ckpt_26411.pt", "/content/ckpts/ckpt_26411.pt"),
            ("runs/compshare_4x4090_phase2b_ei/final_ckpts/p2b_ei_champ_swa3_soup.pt", "/content/ckpts/p2b_ei_champ_swa3_soup.pt"),
            ("runs/release_7tier_v2/stage2c/l4_v2_best.pt", "/content/stage2c_out/l4_v2_best.pt"),
        ]:
            orch.colab_upload_file(SESSION, Path(src), dst)
    else:
        orch.remote_bash(SESSION, "mkdir -p /content/stage2d_ll /content/stage2d_pe /content/stage2d_out /content/tpu_compile_cache")
    print("[Stage2D] Session ready.", flush = True)


def build_remote_script(role_iters: int = 751, max_hours_per_role: float = 2.6) -> str:
    tpl = r"""#!/usr/bin/env bash
set -euo pipefail
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
export OMP_NUM_THREADS=16
export WANDB_DISABLED=true
cd /content/doudizhu
mkdir -p /content/stage2d_ll /content/stage2d_pe /content/stage2d_out

# Reset iteration=1 on L4_V2 so both role branches start cleanly with fresh schedules
python3 - <<'PY_PREP'
import torch
d = torch.load("/content/stage2c_out/l4_v2_best.pt", map_location="cpu", weights_only=False)
d["iteration"] = 1
if "agent_resume_state_dict" not in d:
    d["agent_resume_state_dict"] = d["agent_state_dict"]
torch.save(d, "/content/stage2d_out/role_init.pt")
print("[Stage2D Prep] Wrote /content/stage2d_out/role_init.pt (iter=1)", flush=True)
PY_PREP

COMMON_VRPO_ARGS=(
  --algo-name vrpo
  --game-name doudizhu
  --device tpu
  --model.architecture v1.3
  --model.history-dim 256
  --model.feature-dim 384
  --model.decoder-layers 6
  --model.decoder-heads 8
  --model.state-layers 4
  --model.action-layers 2
  --model.fuse-layers 2
  --amp-dtype none
  --tpu-matmul-precision high
  --tpu-eager-mode defer_and_fuse
  --optimizer.muon-cast-dtype fp32
  --action-encoder-mode vocab
  --use-compile
  --compile-train-step
  --chunked-critic-eval
  --collect-batch-size 2048
  --rollout-batch-size 512
  --opponent-pool-batch-size 512
  --opponent-pool-prob 0.80
  --opponent-pool-temperature 1.0
  --opponent-pool-checkpoints /content/stage2c_out/l4_v2_best.pt /content/ckpts/p2b_ei_champ_swa3_soup.pt /content/ckpts/ckpt_26411.pt
  --opponent-pool-snapshot-interval 250
  --opponent-pool-max-snapshots 3
  --mini-batches 4
  --grad-accum-steps 16
  --tpu-rollout-streams 2
  --tpu-seq-buckets 48 64 80 112
  --replay-buffer-scale 8
  --doudizhu-win-reward-weight 0.5
  --no-role-balanced-advantage
  --agent-merging-beta 0.996
  --ppo.agent-epoch 2
  --vrpo.aux-epoch 4
  --vrpo.replay-buffer-device cpu
  --vrpo.replay-buffer-compact
  --ppo.base-lr 1.8e-5
  --vrpo.base-lr 3.5e-5
  --ppo.base-reg-coef 0.013
  --ppo.base-clip-coef 0.010
  --lr-stable-iterations 500
  --reg-stable-iterations 500
  --critic-warmup-iterations 10
  --kl-anchor-checkpoint /content/stage2d_out/role_init.pt
  --kl-anchor-coef 0.008
  --resume-from /content/stage2d_out/role_init.pt
  --no-resume-optimizer
  --total-iterations __ROLE_ITERS__
  --checkpoint-interval 250
  --max-checkpoints-to-keep 0
  --max-train-hours __MAX_HOURS__
  --probe-interval 250
  --probe-deals 512
  --probe-batch-size 256
  --probe-seed 20267777
)

echo "=== [$(date -u +%FT%TZ)] Stage 2D-1: Landlord-Specialized VRPO (__ROLE_ITERS__ iters) ==="
python3 -m marvel.train "${COMMON_VRPO_ARGS[@]}" \
  --trainable-role landlord \
  --run-name vrpo_v2_landlord_fp32 \
  --logging-dir /content/stage2d_ll \
  --seed 20261216

echo "=== [$(date -u +%FT%TZ)] Stage 2D-2: Peasant-Specialized VRPO (__ROLE_ITERS__ iters) ==="
python3 -m marvel.train "${COMMON_VRPO_ARGS[@]}" \
  --trainable-role peasant \
  --run-name vrpo_v2_peasant_fp32 \
  --logging-dir /content/stage2d_pe \
  --seed 20261217

echo "=== [$(date -u +%FT%TZ)] Stage 2D-Gate: Select Best LL & PE + 10240g Dual-Role Confirm Gate ==="
python3 - <<'PY_GATE'
import json, re, shutil, torch
from pathlib import Path
from marvel.device import import_tpu_if_available
import_tpu_if_available()
torch.set_float32_matmul_precision("high")
from marvel.eval.arena import MarvelCheckpointPolicy, evaluate_head_to_head
from scripts.eval_role_combo import evaluate_role_combo_vs_opponent

out_dir = Path("/content/stage2d_out")
l4_base = Path("/content/stage2c_out/l4_v2_best.pt")
base_26411 = Path("/content/ckpts/ckpt_26411.pt")
p2b_champ = Path("/content/ckpts/p2b_ei_champ_swa3_soup.pt")

def ckpt_iter(p: Path) -> int:
    m = re.search(r"(\d+)", p.stem)
    return int(m.group(1)) if m else -1

def avg_ckpts(paths: list[Path], out_path: Path, weights: list[float] | None = None) -> Path:
    if weights is None:
        weights = [1.0 / len(paths)] * len(paths)
    payloads = [torch.load(str(p), map_location="cpu", weights_only=False) for p in paths]
    base = payloads[-1]
    for k in ("agent_state_dict", "agent_resume_state_dict", "critic_state_dict"):
        if all(k in pl for pl in payloads):
            merged = {}
            for pn, tv in base[k].items():
                if torch.is_floating_point(tv):
                    acc = torch.zeros_like(tv, dtype=torch.float32)
                    for w, pl in zip(weights, payloads):
                        acc.add_(pl[k][pn].float(), alpha=float(w))
                    merged[pn] = acc.to(tv.dtype)
                else:
                    merged[pn] = tv.clone()
            base[k] = merged
    torch.save(base, str(out_path))
    return out_path

def build_role_cands(ckpt_dir: Path, tag: str) -> list[tuple[str, Path]]:
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"), key=ckpt_iter)
    cands: list[tuple[str, Path]] = [(f"{tag}_l4_fallback", l4_base)]
    for c in ckpts:
        cands.append((f"{tag}_{c.stem}", c))
    if len(ckpts) >= 2:
        swa = avg_ckpts(ckpts[-min(3, len(ckpts)):], out_dir / f"{tag}_tail_swa.pt")
        cands.append((f"{tag}_tail_swa", swa))
        soup = avg_ckpts([swa, l4_base], out_dir / f"{tag}_swa_soup_l4.pt", [0.5, 0.5])
        cands.append((f"{tag}_swa_soup_l4", soup))
    return cands

ll_cands = build_role_cands(Path("/content/stage2d_ll/checkpoints"), "ll")
pe_cands = build_role_cands(Path("/content/stage2d_pe/checkpoints"), "pe")

dev = torch.device("tpu")
pol_l4 = MarvelCheckpointPolicy(name="L4_V2", checkpoint=l4_base, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
pol_base = MarvelCheckpointPolicy(name="BASE_26411", checkpoint=base_26411, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
pol_p2b = MarvelCheckpointPolicy(name="P2B_CHAMP", checkpoint=p2b_champ, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")

ll_dev = []
for name, cp in ll_cands:
    pol = MarvelCheckpointPolicy(name=name, checkpoint=cp, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
    rb = evaluate_head_to_head(left_policy=pol, right_policy=pol_base, game_name="doudizhu", num_deals=1024, batch_size=256, seed=20267777)
    rl = evaluate_head_to_head(left_policy=pol, right_policy=pol_l4, game_name="doudizhu", num_deals=1024, batch_size=256, seed=20267777)
    pol.close()
    rec = {
        "name": name, "path": str(cp),
        "ll_vs_base_wp": round(float(rb.as_landlord_win_rate.mean), 5),
        "ll_vs_base_adp": round(float(rb.as_landlord_avg_gain.mean), 5),
        "ll_vs_l4_wp": round(float(rl.as_landlord_win_rate.mean), 5),
        "ll_vs_l4_adp": round(float(rl.as_landlord_avg_gain.mean), 5),
    }
    ll_dev.append(rec)
    print(f"[Dev2D-LL] {name}: LL_vs_BASE={rec['ll_vs_base_wp']*100:.2f}% ({rec['ll_vs_base_adp']:+.4f}) | LL_vs_L4={rec['ll_vs_l4_wp']*100:.2f}% ({rec['ll_vs_l4_adp']:+.4f})", flush=True)

pe_dev = []
for name, cp in pe_cands:
    pol = MarvelCheckpointPolicy(name=name, checkpoint=cp, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
    rb = evaluate_head_to_head(left_policy=pol, right_policy=pol_base, game_name="doudizhu", num_deals=1024, batch_size=256, seed=20267777)
    rl = evaluate_head_to_head(left_policy=pol, right_policy=pol_l4, game_name="doudizhu", num_deals=1024, batch_size=256, seed=20267777)
    pol.close()
    rec = {
        "name": name, "path": str(cp),
        "pe_vs_base_wp": round(float(rb.as_peasants_win_rate.mean), 5),
        "pe_vs_base_adp": round(float(rb.as_peasants_avg_gain.mean), 5),
        "pe_vs_l4_wp": round(float(rl.as_peasants_win_rate.mean), 5),
        "pe_vs_l4_adp": round(float(rl.as_peasants_avg_gain.mean), 5),
    }
    pe_dev.append(rec)
    print(f"[Dev2D-PE] {name}: PE_vs_BASE={rec['pe_vs_base_wp']*100:.2f}% ({rec['pe_vs_base_adp']:+.4f}) | PE_vs_L4={rec['pe_vs_l4_wp']*100:.2f}% ({rec['pe_vs_l4_adp']:+.4f})", flush=True)

best_ll = max(ll_dev, key=lambda r: (r["ll_vs_base_wp"] - 0.5) + (r["ll_vs_l4_wp"] - 0.5) + 0.08 * (r["ll_vs_base_adp"] + r["ll_vs_l4_adp"]))
best_pe = max(pe_dev, key=lambda r: (r["pe_vs_base_wp"] - 0.5) + (r["pe_vs_l4_wp"] - 0.5) + 0.08 * (r["pe_vs_base_adp"] + r["pe_vs_l4_adp"]))

# 10,240g unseen confirm gate: ROLE_COMBO vs BASE_26411, vs L4_V2, vs P2B_CHAMP
pol_ll = MarvelCheckpointPolicy(name=best_ll["name"], checkpoint=Path(best_ll["path"]), device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
pol_pe = MarvelCheckpointPolicy(name=best_pe["name"], checkpoint=Path(best_pe["path"]), device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")

c_vs_base = evaluate_role_combo_vs_opponent(landlord_policy=pol_ll, peasants_policy=pol_pe, opponent_policy=pol_base, combo_name="L4_V2_DUAL", num_deals=5120, batch_size=256, seed=20269999)
c_vs_l4 = evaluate_role_combo_vs_opponent(landlord_policy=pol_ll, peasants_policy=pol_pe, opponent_policy=pol_l4, combo_name="L4_V2_DUAL", num_deals=5120, batch_size=256, seed=20269999)
c_vs_p2b = evaluate_role_combo_vs_opponent(landlord_policy=pol_ll, peasants_policy=pol_pe, opponent_policy=pol_p2b, combo_name="L4_V2_DUAL", num_deals=5120, batch_size=256, seed=20269999)

pol_ll.close()
pol_pe.close()
pol_l4.close()
pol_base.close()
pol_p2b.close()

def pack_res(r):
    return {
        "role_avg_wp": round(float(r.role_avg_win_rate.mean), 5),
        "role_avg_wp_ci": round(float(r.role_avg_win_rate.ci95), 5),
        "role_avg_adp": round(float(r.role_avg_avg_gain.mean), 5),
        "role_avg_adp_ci": round(float(r.role_avg_avg_gain.ci95), 5),
        "ll_wp": round(float(r.as_landlord_win_rate.mean), 5),
        "ll_adp": round(float(r.as_landlord_avg_gain.mean), 5),
        "pe_wp": round(float(r.as_peasants_win_rate.mean), 5),
        "pe_adp": round(float(r.as_peasants_avg_gain.mean), 5),
    }

# Per-role strict check: only adopt specialized weight if it improves or matches L4_V2 on that role in 10240g unseen confirm
final_ll_path = best_ll["path"] if float(c_vs_l4.as_landlord_win_rate.mean) >= 0.50 else str(l4_base)
final_pe_path = best_pe["path"] if float(c_vs_l4.as_peasants_win_rate.mean) >= 0.50 else str(l4_base)

shutil.copy2(final_ll_path, str(out_dir / "policy_landlord_v2.pt"))
shutil.copy2(final_pe_path, str(out_dir / "policy_peasant_v2.pt"))

summary = {
    "selected_ll": best_ll,
    "selected_pe": best_pe,
    "adopted_ll_path": final_ll_path,
    "adopted_pe_path": final_pe_path,
    "confirm_10240g_vs_base": pack_res(c_vs_base),
    "confirm_10240g_vs_l4_v2": pack_res(c_vs_l4),
    "confirm_10240g_vs_p2b": pack_res(c_vs_p2b),
    "ll_dev_2048g": ll_dev,
    "pe_dev_2048g": pe_dev,
}
(out_dir / "stage2d_gate_results.json").write_text(json.dumps(summary, indent=2) + "\n")
print("[Confirm2D 10240g] vs_BASE:", summary["confirm_10240g_vs_base"], flush=True)
print("[Confirm2D 10240g] vs_L4_V2:", summary["confirm_10240g_vs_l4_v2"], flush=True)
print("[Confirm2D 10240g] vs_P2B:", summary["confirm_10240g_vs_p2b"], flush=True)
PY_GATE

echo "STAGE2D_ALL_DONE" > /content/stage2d_out/DONE.flag
echo "=== [$(date -u +%FT%TZ)] STAGE2D_ALL_DONE ==="
"""
    return (
        tpl.replace("__ROLE_ITERS__", str(int(role_iters)))
        .replace("__MAX_HOURS__", str(float(max_hours_per_role)))
    )


def main() -> None:
    LOCAL_S2D.mkdir(parents = True, exist_ok = True)
    ensure_session_ready()
    script_text = build_remote_script(role_iters = 751, max_hours_per_role = 2.6)
    orch.remote_exec_py(
        SESSION,
        f"from pathlib import Path; Path('/content/run_stage2d.sh').write_text({script_text!r}, encoding='utf-8')",
    )
    proc = orch.remote_exec_py(
        SESSION,
        (
            "import os, subprocess\n"
            "from pathlib import Path\n"
            "Path('/content/stage2d_out/DONE.flag').unlink(missing_ok=True)\n"
            "os.chmod('/content/run_stage2d.sh', 0o755)\n"
            "logf = open('/content/stage2d.log', 'wb')\n"
            "p = subprocess.Popen(['bash', '/content/run_stage2d.sh'], stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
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
            done_flag=0; [ -f /content/stage2d_out/DONE.flag ] && done_flag=1 || true
            alive=$(ps -ef | grep -E "run_stage2d|marvel.train|PY_GATE" | grep -v grep | wc -l || true)
            echo "DONE=${done_flag} ALIVE=${alive}"
            echo "---LOG---"
            tail -n 6 /content/stage2d.log 2>/dev/null || true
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
            f"[S2D Heartbeat #{poll_idx} {time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"done={done_flag} alive={alive}",
            flush = True,
        )
        for l in log_tail[-3:]:
            print("  |", l, flush = True)

        if done_flag:
            break
        if alive == 0:
            full_tail = orch.remote_bash(SESSION, "tail -n 60 /content/stage2d.log", check = False)
            print("[ERROR] Remote Stage 2D exited without DONE.flag:\n" + full_tail.stdout, flush = True)
            sys.exit(1)

    for rpath, lpath in [
        ("/content/stage2d_out/stage2d_gate_results.json", LOCAL_S2D / "stage2d_gate_results.json"),
        ("/content/stage2d_out/policy_landlord_v2.pt", LOCAL_S2D / "policy_landlord_v2.pt"),
        ("/content/stage2d_out/policy_peasant_v2.pt", LOCAL_S2D / "policy_peasant_v2.pt"),
        ("/content/stage2d.log", LOCAL_S2D / "stage2d.log"),
    ]:
        try:
            orch.colab_download_file(SESSION, rpath, lpath)
        except Exception as exc:
            print(f"[Warn] Failed downloading {rpath}: {exc}", flush = True)
    print("[Stage2D] COMPLETE. Gate summary:", flush = True)
    print((LOCAL_S2D / "stage2d_gate_results.json").read_text(encoding = "utf-8"), flush = True)


if __name__ == "__main__":
    main()
