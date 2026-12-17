#!/usr/bin/env python3
"""Heartbeat-protected Stage 2C driver: Pure FP32 VRPO from distill_v2_best -> L4_V2 + 10240g Confirm Gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpu_orchestrator as orch

SESSION = "ddz-v2-run"
LOCAL_ROOT = Path("runs/release_7tier_v2")
LOCAL_S2C = LOCAL_ROOT / "stage2c"
LOCAL_S2C_CKPTS = LOCAL_S2C / "ckpts"


def ensure_session_ready() -> None:
    """Verify remote session has code + checkpoints + distill_v2_best.pt (re-upload if needed)."""
    chk = orch.remote_bash(
        SESSION,
        "test -d /content/doudizhu && test -f /content/ckpts/ckpt_26411.pt && test -f /content/stage2_out/distill_v2_best.pt && echo READY || echo NEED_BOOT",
        check = False,
    )
    if "READY" not in chk.stdout:
        print("[Stage2C] Bootstrapping/uploading missing artifacts to session...", flush = True)
        orch.sync_code_to_colab(SESSION)
        orch.setup_remote_tpu_env(SESSION, force = False)
        orch.remote_bash(
            SESSION,
            "mkdir -p /content/ckpts /content/stage2_out /content/stage2c_vrpo /content/stage2c_out /content/tpu_compile_cache",
        )
        for src, dst in [
            ("runs/drive_stage/base_cuda_26411/checkpoints/ckpt_26411.pt", "/content/ckpts/ckpt_26411.pt"),
            ("runs/compshare_4x4090_phase2b_ei/final_ckpts/p2b_ei_champ_swa3_soup.pt", "/content/ckpts/p2b_ei_champ_swa3_soup.pt"),
            ("runs/release_7tier_v2/stage2ab/distill_v2_best.pt", "/content/stage2_out/distill_v2_best.pt"),
        ]:
            orch.colab_upload_file(SESSION, Path(src), dst)
    else:
        orch.sync_code_to_colab(SESSION)
        orch.remote_bash(SESSION, "mkdir -p /content/stage2c_vrpo /content/stage2c_out /content/tpu_compile_cache")
    print("[Stage2C] Session ready.", flush = True)


def build_remote_script(total_iters: int = 2001, max_hours: float = 7.5) -> str:
    tpl = r"""#!/usr/bin/env bash
set -euo pipefail
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
export OMP_NUM_THREADS=16
export WANDB_DISABLED=true
cd /content/doudizhu
mkdir -p /content/stage2c_vrpo /content/stage2c_out

# Ensure resume checkpoint has iteration=1 and valid critic_state_dict from P2B_EI_CHAMP
python3 - <<'PY_PREP'
import torch
from pathlib import Path
src = Path("/content/stage2_out/soup_v2_cons_05.pt")
if not src.exists():
    src = Path("/content/stage2_out/distill_v2_best.pt")
base = torch.load("/content/ckpts/p2b_ei_champ_swa3_soup.pt", map_location="cpu", weights_only=False)
d = torch.load(str(src), map_location="cpu", weights_only=False)
d["iteration"] = 1
if "critic_state_dict" not in d:
    d["critic_state_dict"] = base["critic_state_dict"]
if "agent_resume_state_dict" not in d:
    d["agent_resume_state_dict"] = d["agent_state_dict"]
torch.save(d, "/content/stage2c_out/vrpo_init.pt")
print(f"[Stage2C Prep] Wrote /content/stage2c_out/vrpo_init.pt from {src.name} (iter=1)", flush=True)
PY_PREP

echo "=== [$(date -u +%FT%TZ)] Stage 2C: Pure FP32 VRPO (total_iters=__TOTAL_ITERS__, max_hours=__MAX_HOURS__h) ==="
python3 -m marvel.train \
  --algo-name vrpo \
  --game-name doudizhu \
  --device tpu \
  --model.architecture v1.3 \
  --model.history-dim 256 \
  --model.feature-dim 384 \
  --model.decoder-layers 6 \
  --model.decoder-heads 8 \
  --model.state-layers 4 \
  --model.action-layers 2 \
  --model.fuse-layers 2 \
  --amp-dtype none \
  --tpu-matmul-precision high \
  --tpu-eager-mode defer_and_fuse \
  --optimizer.muon-cast-dtype fp32 \
  --action-encoder-mode vocab \
  --use-compile \
  --compile-train-step \
  --chunked-critic-eval \
  --collect-batch-size 2048 \
  --rollout-batch-size 512 \
  --opponent-pool-batch-size 512 \
  --opponent-pool-prob 0.25 \
  --opponent-pool-temperature 1.0 \
  --opponent-pool-checkpoints /content/ckpts/ckpt_26411.pt /content/ckpts/p2b_ei_champ_swa3_soup.pt \
  --opponent-pool-snapshot-interval 400 \
  --opponent-pool-max-snapshots 4 \
  --mini-batches 4 \
  --grad-accum-steps 16 \
  --tpu-rollout-streams 2 \
  --tpu-seq-buckets 48 64 80 112 \
  --replay-buffer-scale 8 \
  --doudizhu-win-reward-weight 0.5 \
  --no-role-balanced-advantage \
  --agent-merging-beta 0.998 \
  --ppo.agent-epoch 2 \
  --vrpo.aux-epoch 4 \
  --vrpo.replay-buffer-device cpu \
  --vrpo.replay-buffer-compact \
  --ppo.base-lr 2.0e-5 \
  --vrpo.base-lr 4.0e-5 \
  --ppo.base-reg-coef 0.013 \
  --ppo.base-clip-coef 0.010 \
  --lr-stable-iterations 1400 \
  --reg-stable-iterations 1400 \
  --critic-warmup-iterations 15 \
  --kl-anchor-checkpoint /content/stage2c_out/vrpo_init.pt \
  --kl-anchor-coef 0.005 \
  --resume-from /content/stage2c_out/vrpo_init.pt \
  --no-resume-optimizer \
  --total-iterations __TOTAL_ITERS__ \
  --checkpoint-interval 250 \
  --max-checkpoints-to-keep 0 \
  --max-train-hours __MAX_HOURS__ \
  --probe-interval 250 \
  --probe-deals 512 \
  --probe-batch-size 256 \
  --probe-seed 20267777 \
  --run-name vrpo_v2_l4_fp32 \
  --logging-dir /content/stage2c_vrpo \
  --seed 20261215

echo "=== [$(date -u +%FT%TZ)] Stage 2C-Gate: SWA/Soup + 2560g Dev Gate + 10240g Unseen Confirm Gate ==="
python3 - <<'PY_GATE'
import json, re, shutil, torch
from pathlib import Path
from marvel.device import import_tpu_if_available
import_tpu_if_available()
torch.set_float32_matmul_precision("high")
from marvel.eval.arena import MarvelCheckpointPolicy, evaluate_head_to_head

ckpt_dir = Path("/content/stage2c_vrpo/checkpoints")
out_dir = Path("/content/stage2c_out")
out_dir.mkdir(parents=True, exist_ok=True)

def ckpt_iter(p: Path) -> int:
    m = re.search(r"(\d+)", p.stem)
    return int(m.group(1)) if m else -1

ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"), key=ckpt_iter)
if not ckpts:
    raise RuntimeError(f"No checkpoints found in {ckpt_dir}")
print(f"[Gate2C] Found {len(ckpts)} VRPO checkpoints: {[c.name for c in ckpts]}", flush=True)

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

base_26411 = Path("/content/ckpts/ckpt_26411.pt")
p2b_champ = Path("/content/ckpts/p2b_ei_champ_swa3_soup.pt")
init_ckpt = Path("/content/stage2c_out/vrpo_init.pt")

cands: list[tuple[str, Path]] = []
# Evaluate every saved checkpoint + tail SWA-3 + soup with P2B_CHAMP
for c in ckpts[-4:]:
    cands.append((c.stem, c))
if len(ckpts) >= 3:
    tail_swa = avg_ckpts(ckpts[-3:], out_dir / "vrpo_v2_tail_swa3.pt")
    cands.append(("vrpo_v2_tail_swa3", tail_swa))
    soup_p2b = avg_ckpts([tail_swa, p2b_champ], out_dir / "vrpo_v2_swa3_soup_p2b.pt", [0.5, 0.5])
    cands.append(("vrpo_v2_swa3_soup_p2b", soup_p2b))
    soup_7030 = avg_ckpts([tail_swa, p2b_champ], out_dir / "vrpo_v2_swa3_soup_7030.pt", [0.7, 0.3])
    cands.append(("vrpo_v2_swa3_soup_7030", soup_7030))
else:
    soup_p2b = avg_ckpts([ckpts[-1], p2b_champ], out_dir / "vrpo_v2_last_soup_p2b.pt", [0.5, 0.5])
    cands.append(("vrpo_v2_last_soup_p2b", soup_p2b))

dev = torch.device("tpu")
pol_base = MarvelCheckpointPolicy(name="BASE_26411", checkpoint=base_26411, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
pol_p2b = MarvelCheckpointPolicy(name="P2B_CHAMP", checkpoint=p2b_champ, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")

dev_results = []
for name, cp in cands:
    pol = MarvelCheckpointPolicy(name=name, checkpoint=cp, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
    rb = evaluate_head_to_head(left_policy=pol, right_policy=pol_base, game_name="doudizhu", num_deals=1280, batch_size=256, seed=20267777)
    rp = evaluate_head_to_head(left_policy=pol, right_policy=pol_p2b, game_name="doudizhu", num_deals=1280, batch_size=256, seed=20267777)
    pol.close()
    rec = {
        "name": name,
        "path": str(cp),
        "vs_base_wp": round(float(rb.role_avg_win_rate.mean), 5),
        "vs_base_adp": round(float(rb.role_avg_avg_gain.mean), 5),
        "vs_base_ll_wp": round(float(rb.as_landlord_win_rate.mean), 5),
        "vs_base_pe_wp": round(float(rb.as_peasants_win_rate.mean), 5),
        "vs_p2b_wp": round(float(rp.role_avg_win_rate.mean), 5),
        "vs_p2b_adp": round(float(rp.role_avg_avg_gain.mean), 5),
        "vs_p2b_ll_wp": round(float(rp.as_landlord_win_rate.mean), 5),
        "vs_p2b_pe_wp": round(float(rp.as_peasants_win_rate.mean), 5),
    }
    dev_results.append(rec)
    print(f"[Dev2C 2560g] {name}: vs_BASE={rec['vs_base_wp']*100:.2f}% ({rec['vs_base_adp']:+.4f}) | vs_P2B={rec['vs_p2b_wp']*100:.2f}% ({rec['vs_p2b_adp']:+.4f})", flush=True)

# Pick top 2 by combined dual-anchor score for 10,240g unseen confirm gate (seed=20269999)
def score_fn(r):
    return (r["vs_base_wp"] - 0.5) + (r["vs_p2b_wp"] - 0.5) + 0.08 * (r["vs_base_adp"] + r["vs_p2b_adp"])

top2 = sorted(dev_results, key=score_fn, reverse=True)[:2]
confirm_results = []
for item in top2:
    cp = Path(item["path"])
    name = item["name"]
    pol = MarvelCheckpointPolicy(name=name, checkpoint=cp, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
    rb = evaluate_head_to_head(left_policy=pol, right_policy=pol_base, game_name="doudizhu", num_deals=5120, batch_size=256, seed=20269999)
    rp = evaluate_head_to_head(left_policy=pol, right_policy=pol_p2b, game_name="doudizhu", num_deals=5120, batch_size=256, seed=20269999)
    pol.close()
    rec = {
        "name": name,
        "path": str(cp),
        "num_games": 10240,
        "seed": 20269999,
        "vs_base_wp": round(float(rb.role_avg_win_rate.mean), 5),
        "vs_base_wp_ci": round(float(rb.role_avg_win_rate.ci95), 5),
        "vs_base_adp": round(float(rb.role_avg_avg_gain.mean), 5),
        "vs_base_adp_ci": round(float(rb.role_avg_avg_gain.ci95), 5),
        "vs_base_ll_wp": round(float(rb.as_landlord_win_rate.mean), 5),
        "vs_base_pe_wp": round(float(rb.as_peasants_win_rate.mean), 5),
        "vs_p2b_wp": round(float(rp.role_avg_win_rate.mean), 5),
        "vs_p2b_wp_ci": round(float(rp.role_avg_win_rate.ci95), 5),
        "vs_p2b_adp": round(float(rp.role_avg_avg_gain.mean), 5),
        "vs_p2b_adp_ci": round(float(rp.role_avg_avg_gain.ci95), 5),
        "vs_p2b_ll_wp": round(float(rp.as_landlord_win_rate.mean), 5),
        "vs_p2b_pe_wp": round(float(rp.as_peasants_win_rate.mean), 5),
    }
    confirm_results.append(rec)
    print(f"[Confirm2C 10240g] {name}: vs_BASE={rec['vs_base_wp']*100:.2f}%±{rec['vs_base_wp_ci']*100:.2f}% ({rec['vs_base_adp']:+.4f}) | vs_P2B={rec['vs_p2b_wp']*100:.2f}%±{rec['vs_p2b_wp_ci']*100:.2f}% ({rec['vs_p2b_adp']:+.4f})", flush=True)

# Also evaluate P2B_CHAMP baseline on exact same 10,240g unseen confirm seed=20269999
rb_p2b_ref = evaluate_head_to_head(left_policy=pol_p2b, right_policy=pol_base, game_name="doudizhu", num_deals=5120, batch_size=256, seed=20269999)
p2b_confirm_ref = {
    "name": "P2B_CHAMP_REF",
    "path": str(p2b_champ),
    "num_games": 10240,
    "seed": 20269999,
    "vs_base_wp": round(float(rb_p2b_ref.role_avg_win_rate.mean), 5),
    "vs_base_wp_ci": round(float(rb_p2b_ref.role_avg_win_rate.ci95), 5),
    "vs_base_adp": round(float(rb_p2b_ref.role_avg_avg_gain.mean), 5),
    "vs_base_adp_ci": round(float(rb_p2b_ref.role_avg_avg_gain.ci95), 5),
    "vs_base_ll_wp": round(float(rb_p2b_ref.as_landlord_win_rate.mean), 5),
    "vs_base_pe_wp": round(float(rb_p2b_ref.as_peasants_win_rate.mean), 5),
    "vs_p2b_wp": 0.5,
    "vs_p2b_wp_ci": 0.0,
    "vs_p2b_adp": 0.0,
    "vs_p2b_adp_ci": 0.0,
    "vs_p2b_ll_wp": 0.5,
    "vs_p2b_pe_wp": 0.5,
}
print(f"[Confirm2C REF 10240g] P2B_CHAMP: vs_BASE={p2b_confirm_ref['vs_base_wp']*100:.2f}%±{p2b_confirm_ref['vs_base_wp_ci']*100:.2f}% ({p2b_confirm_ref['vs_base_adp']:+.4f})", flush=True)

pol_base.close()
pol_p2b.close()

winner = max(confirm_results + [p2b_confirm_ref], key=score_fn)
promoted_from = winner["path"]
promoted_name = winner["name"]

shutil.copy2(promoted_from, str(out_dir / "l4_v2_best.pt"))
summary = {
    "winner": winner,
    "p2b_ref_10240g": p2b_confirm_ref,
    "confirm_10240g": confirm_results,
    "dev_2560g": dev_results,
}
(out_dir / "stage2c_gate_results.json").write_text(json.dumps(summary, indent=2) + "\n")
print("[Gate2C WINNER]", promoted_name, "->", str(out_dir / "l4_v2_best.pt"), flush=True)
PY_GATE

echo "STAGE2C_ALL_DONE" > /content/stage2c_out/DONE.flag
echo "=== [$(date -u +%FT%TZ)] STAGE2C_ALL_DONE ==="
"""
    return (
        tpl.replace("__TOTAL_ITERS__", str(int(total_iters)))
        .replace("__MAX_HOURS__", str(float(max_hours)))
    )


def main() -> None:
    LOCAL_S2C.mkdir(parents = True, exist_ok = True)
    LOCAL_S2C_CKPTS.mkdir(parents = True, exist_ok = True)
    ensure_session_ready()
    script_text = build_remote_script(total_iters = 2001, max_hours = 7.5)
    orch.remote_exec_py(
        SESSION,
        f"from pathlib import Path; Path('/content/run_stage2c.sh').write_text({script_text!r}, encoding='utf-8')",
    )
    proc = orch.remote_exec_py(
        SESSION,
        (
            "import os, subprocess\n"
            "from pathlib import Path\n"
            "Path('/content/stage2c_out/DONE.flag').unlink(missing_ok=True)\n"
            "os.chmod('/content/run_stage2c.sh', 0o755)\n"
            "logf = open('/content/stage2c.log', 'wb')\n"
            "p = subprocess.Popen(['bash', '/content/run_stage2c.sh'], stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
            "logf.close()\n"
            "print(f'STARTED_PID={p.pid}', flush=True)\n"
        ),
    )
    print(proc.stdout.strip(), flush = True)

    synced_ckpts: set[str] = {p.name for p in LOCAL_S2C_CKPTS.glob("ckpt_*.pt")}
    poll_idx = 0
    while True:
        time.sleep(240)
        poll_idx += 1
        st = orch.remote_bash(
            SESSION,
            """
            done_flag=0; [ -f /content/stage2c_out/DONE.flag ] && done_flag=1 || true
            alive=$(ps -ef | grep -E "run_stage2c|marvel.train|PY_GATE" | grep -v grep | wc -l || true)
            echo "DONE=${done_flag} ALIVE=${alive}"
            ls -1 /content/stage2c_vrpo/checkpoints/ckpt_*.pt 2>/dev/null | xargs -r -n1 basename || true
            echo "---LOG---"
            tail -n 6 /content/stage2c.log 2>/dev/null || true
            """,
            check = False,
            timeout = 120,
        )
        done_flag = False
        alive = 0
        remote_ckpts: list[str] = []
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
            elif ln.startswith("ckpt_") and ln.endswith(".pt"):
                remote_ckpts.append(ln)

        # Incrementally back up completed checkpoints (skip newest if still possibly writing by backing up all except if download fails)
        for cname in remote_ckpts:
            if cname not in synced_ckpts:
                try:
                    orch.colab_download_file(SESSION, f"/content/stage2c_vrpo/checkpoints/{cname}", LOCAL_S2C_CKPTS / cname)
                    synced_ckpts.add(cname)
                except Exception as exc:
                    print(f"[Warn] Ckpt backup deferred ({cname}): {exc}", flush = True)

        print(
            f"[S2C Heartbeat #{poll_idx} {time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"done={done_flag} alive={alive} ckpts={len(synced_ckpts)}/{len(remote_ckpts)}",
            flush = True,
        )
        for l in log_tail[-3:]:
            print("  |", l, flush = True)

        if done_flag:
            break
        if alive == 0:
            full_tail = orch.remote_bash(SESSION, "tail -n 60 /content/stage2c.log", check = False)
            print("[ERROR] Remote Stage 2C exited without DONE.flag:\n" + full_tail.stdout, flush = True)
            sys.exit(1)

    for rpath, lpath in [
        ("/content/stage2c_out/stage2c_gate_results.json", LOCAL_S2C / "stage2c_gate_results.json"),
        ("/content/stage2c_out/l4_v2_best.pt", LOCAL_S2C / "l4_v2_best.pt"),
        ("/content/stage2c.log", LOCAL_S2C / "stage2c.log"),
    ]:
        try:
            orch.colab_download_file(SESSION, rpath, lpath)
        except Exception as exc:
            print(f"[Warn] Failed downloading {rpath}: {exc}", flush = True)
    print("[Stage2C] COMPLETE. Gate summary:", flush = True)
    print((LOCAL_S2C / "stage2c_gate_results.json").read_text(encoding = "utf-8"), flush = True)


if __name__ == "__main__":
    main()
