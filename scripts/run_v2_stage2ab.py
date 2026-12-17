#!/usr/bin/env python3
"""Heartbeat-protected Stage 2A (EI v2 search teacher export) + Stage 2B (anchored distill + Dev Gate) driver."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpu_orchestrator as orch

SESSION = "ddz-v2-run"
LOCAL_ROOT = Path("runs/release_7tier_v2")
LOCAL_SHARDS = LOCAL_ROOT / "ei_v2_dataset"
LOCAL_S2 = LOCAL_ROOT / "stage2ab"


def bootstrap_session() -> None:
    orch.sync_code_to_colab(SESSION)
    orch.setup_remote_tpu_env(SESSION, force = True)
    orch.remote_bash(
        SESSION,
        "mkdir -p /content/ckpts /content/ei_v2_dataset /content/stage2_out /content/tpu_compile_cache",
    )
    ckpts = [
        ("runs/release_7tier_p0_p2/export/policy.pt", "/content/ckpts/policy.pt"),
        ("runs/release_7tier_p0_p2/export/yomi.pt", "/content/ckpts/yomi.pt"),
        ("runs/drive_stage/base_cuda_26411/checkpoints/ckpt_26411.pt", "/content/ckpts/ckpt_26411.pt"),
        ("runs/release_7tier_p0_p2/export/novice.pt", "/content/ckpts/novice.pt"),
        ("runs/release_7tier_p0_p2/export/beginner.pt", "/content/ckpts/beginner.pt"),
        ("runs/release_7tier_p0_p2/export/casual.pt", "/content/ckpts/casual.pt"),
        ("runs/release_7tier_p0_p2/export/intermediate.pt", "/content/ckpts/intermediate.pt"),
        ("runs/compshare_4x4090_phase2b_ei/final_ckpts/p2b_ei_champ_swa3_soup.pt", "/content/ckpts/p2b_ei_champ_swa3_soup.pt"),
        ("runs/compshare_4x4090_p2b_yomi21_release/yomi_v21_p2b_champ.pt", "/content/ckpts/yomi_v21_p2b_champ.pt"),
    ]
    for src, dst in ckpts:
        orch.colab_upload_file(SESSION, Path(src), dst)
    # Re-upload any previously downloaded local shards so export resumes cleanly if needed.
    LOCAL_SHARDS.mkdir(parents = True, exist_ok = True)
    existing = sorted(LOCAL_SHARDS.glob("shard*.pt"))
    for sh in existing:
        orch.colab_upload_file(SESSION, sh, f"/content/ei_v2_dataset/{sh.name}")
    print(f"[Driver] Session '{SESSION}' bootstrapped (restored {len(existing)} local shard(s)).", flush = True)


def build_remote_script(
    target_samples: int,
    max_minutes: float,
    shard_prefix: str = "shard",
    seed: int = 20261215,
) -> str:
    tpl = r"""#!/usr/bin/env bash
set -euo pipefail
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
export OMP_NUM_THREADS=16
export WANDB_DISABLED=true
cd /content/doudizhu
mkdir -p /content/ei_v2_dataset /content/stage2_out

if [ "__TARGET_SAMPLES__" -gt 0 ]; then
  echo "=== [$(date -u +%FT%TZ)] Stage 2A: Exporting EI v2 Teacher Dataset (target=__TARGET_SAMPLES__, prefix=__SHARD_PREFIX__, seed=__SEED__, max=__MAX_MINUTES__m) ==="
  python3 scripts/export_search_teacher_dataset.py \
    --policy-checkpoint /content/ckpts/p2b_ei_champ_swa3_soup.pt \
    --belief-checkpoint /content/ckpts/yomi.pt \
    --out-dir /content/ei_v2_dataset \
    --shard-prefix __SHARD_PREFIX__ \
    --target-samples __TARGET_SAMPLES__ --shard-size 2000 --max-minutes __MAX_MINUTES__ \
    --devices tpu --num-workers 1 --worker-threads 8 --endgame-threads 16 --batch-size 64 \
    --routine hybrid --hybrid-midgame-routine rollout-crn \
    --midgame-budget 8 --midgame-beta 2.5 --midgame-top1-thresh 0.65 \
    --max-actions 4 --no-endgame-critic-fallback --force-one-move-win \
    --endgame-cards-thresh 22 --endgame-min-player-cards 0 --endgame-top1-thresh 1.0 \
    --endgame-budget 16 --endgame-beta 2.0 --endgame-max-nodes 150000 \
    --low-entropy-keep-prob 0.15 --yomi-batch-max-particles 256 \
    --seed __SEED__
fi

echo "=== [$(date -u +%FT%TZ)] Stage 2B-1: Anchored Policy Distill (cons: lr=5e-5, 3ep, anchor_kl=0.05) ==="
python3 scripts/train_search_distill.py \
  --dataset-dir /content/ei_v2_dataset \
  --init-checkpoint /content/ckpts/p2b_ei_champ_swa3_soup.pt \
  --out-dir /content/stage2_out/d_v2_cons \
  --device tpu --epochs 3 --batch-size 64 --grad-accum-steps 4 --static-seq-len 128 \
  --lr 5e-5 --min-lr 1e-5 --critic-loss-weight 0.0 --anchor-kl-coef 0.05 \
  --correct-one-move-win --endgame-weight 2.0 --bomb-div-weight 3.0 --routine-weight 1.0 \
  --amp-dtype none --muon-cast-dtype fp32 --num-workers 2 --save-checkpoint

echo "=== [$(date -u +%FT%TZ)] Stage 2B-2: Anchored Policy Distill (bal: lr=1e-4, 4ep, anchor_kl=0.03) ==="
python3 scripts/train_search_distill.py \
  --dataset-dir /content/ei_v2_dataset \
  --init-checkpoint /content/ckpts/p2b_ei_champ_swa3_soup.pt \
  --out-dir /content/stage2_out/d_v2_bal \
  --device tpu --epochs 4 --batch-size 64 --grad-accum-steps 4 --static-seq-len 128 \
  --lr 1e-4 --min-lr 2e-5 --critic-loss-weight 0.0 --anchor-kl-coef 0.03 \
  --correct-one-move-win --endgame-weight 2.0 --bomb-div-weight 3.0 --routine-weight 1.0 \
  --amp-dtype none --muon-cast-dtype fp32 --num-workers 2 --save-checkpoint

echo "=== [$(date -u +%FT%TZ)] Stage 2B-3: Build Soups & Run 2560g Dual-Anchor Dev Gate ==="
python3 - <<'PY_GATE'
import json, shutil, torch
from pathlib import Path
from marvel.device import import_tpu_if_available
import_tpu_if_available()
torch.set_float32_matmul_precision("high")
from marvel.eval.arena import MarvelCheckpointPolicy, evaluate_head_to_head

base_path = Path("/content/ckpts/p2b_ei_champ_swa3_soup.pt")
anchor_path = Path("/content/ckpts/ckpt_26411.pt")
cons_path = Path("/content/stage2_out/d_v2_cons/search_distill_final.pt")
bal_path = Path("/content/stage2_out/d_v2_bal/search_distill_final.pt")
base_payload = torch.load(str(base_path), map_location="cpu", weights_only=False)

def make_soup(p_a: Path, out_p: Path, alpha: float = 0.5) -> None:
    a = torch.load(str(p_a), map_location="cpu", weights_only=False)
    for k in ("agent_state_dict", "agent_resume_state_dict"):
        if k in a and k in base_payload:
            merged = {}
            for pn, tv in a[k].items():
                if torch.is_floating_point(tv):
                    merged[pn] = (alpha * tv.float() + (1.0 - alpha) * base_payload[k][pn].float()).to(tv.dtype)
                else:
                    merged[pn] = tv.clone()
            a[k] = merged
    a["critic_state_dict"] = base_payload["critic_state_dict"]
    a["iteration"] = 1
    torch.save(a, str(out_p))

soup_cons = Path("/content/stage2_out/soup_v2_cons_05.pt")
soup_bal = Path("/content/stage2_out/soup_v2_bal_05.pt")
make_soup(cons_path, soup_cons, 0.5)
make_soup(bal_path, soup_bal, 0.5)

for p in (cons_path, bal_path):
    d = torch.load(str(p), map_location="cpu", weights_only=False)
    d["critic_state_dict"] = base_payload["critic_state_dict"]
    d["iteration"] = 1
    torch.save(d, str(p))

dev = torch.device("tpu")
pol_p2b = MarvelCheckpointPolicy(name="P2B_CHAMP", checkpoint=base_path, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
pol_26411 = MarvelCheckpointPolicy(name="BASE_26411", checkpoint=anchor_path, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")

r_p2b_base = evaluate_head_to_head(left_policy=pol_p2b, right_policy=pol_26411, game_name="doudizhu", num_deals=1280, batch_size=256, seed=20267777)
base_ref = {
    "name": "P2B_CHAMP",
    "path": str(base_path),
    "vs_p2b_wp": 0.5,
    "vs_p2b_wp_ci": 0.0,
    "vs_p2b_adp": 0.0,
    "vs_p2b_ll_wp": 0.5,
    "vs_p2b_pe_wp": 0.5,
    "vs_base_wp": round(float(r_p2b_base.role_avg_win_rate.mean), 5),
    "vs_base_wp_ci": round(float(r_p2b_base.role_avg_win_rate.ci95), 5),
    "vs_base_adp": round(float(r_p2b_base.role_avg_avg_gain.mean), 5),
    "vs_base_ll_wp": round(float(r_p2b_base.as_landlord_win_rate.mean), 5),
    "vs_base_pe_wp": round(float(r_p2b_base.as_peasants_win_rate.mean), 5),
}
print(f"[Gate2B REF] P2B_CHAMP: vs_BASE={base_ref['vs_base_wp']*100:.2f}% ({base_ref['vs_base_adp']:+.4f})", flush=True)

cands = [
    ("d_v2_cons", cons_path),
    ("d_v2_bal", bal_path),
    ("soup_v2_cons_05", soup_cons),
    ("soup_v2_bal_05", soup_bal),
]
results = [base_ref]
for name, cp in cands:
    pol_c = MarvelCheckpointPolicy(name=name, checkpoint=cp, device=dev, action_temp=0.0, amp_dtype="none", use_compile=True, tpu_matmul_precision="high")
    r_p2b = evaluate_head_to_head(left_policy=pol_c, right_policy=pol_p2b, game_name="doudizhu", num_deals=1280, batch_size=256, seed=20267777)
    r_base = evaluate_head_to_head(left_policy=pol_c, right_policy=pol_26411, game_name="doudizhu", num_deals=1280, batch_size=256, seed=20267777)
    pol_c.close()
    rec = {
        "name": name,
        "path": str(cp),
        "vs_p2b_wp": round(float(r_p2b.role_avg_win_rate.mean), 5),
        "vs_p2b_wp_ci": round(float(r_p2b.role_avg_win_rate.ci95), 5),
        "vs_p2b_adp": round(float(r_p2b.role_avg_avg_gain.mean), 5),
        "vs_p2b_ll_wp": round(float(r_p2b.as_landlord_win_rate.mean), 5),
        "vs_p2b_pe_wp": round(float(r_p2b.as_peasants_win_rate.mean), 5),
        "vs_base_wp": round(float(r_base.role_avg_win_rate.mean), 5),
        "vs_base_wp_ci": round(float(r_base.role_avg_win_rate.ci95), 5),
        "vs_base_adp": round(float(r_base.role_avg_avg_gain.mean), 5),
        "vs_base_ll_wp": round(float(r_base.as_landlord_win_rate.mean), 5),
        "vs_base_pe_wp": round(float(r_base.as_peasants_win_rate.mean), 5),
    }
    results.append(rec)
    print(f"[Gate2B] {name}: vs_P2B={rec['vs_p2b_wp']*100:.2f}% ({rec['vs_p2b_adp']:+.4f}) | vs_BASE={rec['vs_base_wp']*100:.2f}% ({rec['vs_base_adp']:+.4f})", flush=True)

pol_p2b.close()
pol_26411.close()

best = max(results, key=lambda r: (r["vs_p2b_wp"] - 0.5) + (r["vs_base_wp"] - 0.5) + 0.08 * (r["vs_p2b_adp"] + r["vs_base_adp"]))
Path("/content/stage2_out/stage2b_gate_results.json").write_text(json.dumps({"best": best, "candidates": results}, indent=2) + "\n")
shutil.copy2(best["path"], "/content/stage2_out/distill_v2_best.pt")
print("[Gate2B BEST]", best["name"], best["path"], flush=True)
PY_GATE

echo "STAGE2AB_ALL_DONE" > /content/stage2_out/DONE.flag
echo "=== [$(date -u +%FT%TZ)] STAGE2AB_ALL_DONE ==="
"""
    return (
        tpl.replace("__TARGET_SAMPLES__", str(int(target_samples)))
        .replace("__MAX_MINUTES__", str(float(max_minutes)))
        .replace("__SHARD_PREFIX__", str(shard_prefix))
        .replace("__SEED__", str(int(seed)))
    )


def main() -> None:
    LOCAL_SHARDS.mkdir(parents = True, exist_ok = True)
    LOCAL_S2.mkdir(parents = True, exist_ok = True)
    existing_shards = sorted(LOCAL_SHARDS.glob("shard*.pt"))
    existing_samples = len(existing_shards) * 2000
    remaining_samples = max(0, 75000 - existing_samples)
    shard_prefix = f"shard_r{len(existing_shards)}" if existing_shards else "shard"
    export_seed = 20261215 + len(existing_shards) * 1009
    print(
        f"[Driver] Local shards={len(existing_shards)} (~{existing_samples} samples) -> "
        f"remaining_target={remaining_samples}, prefix={shard_prefix}, seed={export_seed}",
        flush = True,
    )
    bootstrap_session()
    script_text = build_remote_script(
        target_samples = remaining_samples,
        max_minutes = 135.0,
        shard_prefix = shard_prefix,
        seed = export_seed,
    )
    orch.remote_exec_py(
        SESSION,
        f"from pathlib import Path; Path('/content/run_stage2ab.sh').write_text({script_text!r}, encoding='utf-8')",
    )
    proc = orch.remote_exec_py(
        SESSION,
        (
            "import os, subprocess\n"
            "os.chmod('/content/run_stage2ab.sh', 0o755)\n"
            "logf = open('/content/stage2ab.log', 'wb')\n"
            "p = subprocess.Popen(['bash', '/content/run_stage2ab.sh'], stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
            "logf.close()\n"
            "print(f'STARTED_PID={p.pid}', flush=True)\n"
        ),
    )
    print(proc.stdout.strip(), flush = True)

    synced_shards: set[str] = {p.name for p in LOCAL_SHARDS.glob("shard*.pt")}
    poll_idx = 0
    while True:
        time.sleep(240)  # 4-minute heartbeat keeps Colab kernel alive & incrementally backs up shards
        poll_idx += 1
        st = orch.remote_bash(
            SESSION,
            """
            done_flag=0; [ -f /content/stage2_out/DONE.flag ] && done_flag=1
            alive=$(ps -ef | grep -E "run_stage2ab|export_search_teacher|train_search_distill|PY_GATE" | grep -v grep | wc -l)
            echo "DONE=${done_flag} ALIVE=${alive}"
            ls -1 /content/ei_v2_dataset/shard*.pt 2>/dev/null | xargs -r -n1 basename || true
            echo "---LOG---"
            tail -n 6 /content/stage2ab.log 2>/dev/null || true
            """,
            check = False,
            timeout = 120,
        )
        lines = st.stdout.splitlines()
        done_flag = False
        alive = 0
        remote_shards: list[str] = []
        in_log = False
        log_tail: list[str] = []
        for ln in lines:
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
            elif ln.startswith("shard") and ln.endswith(".pt"):
                remote_shards.append(ln)

        # Incrementally pull newly completed shards
        new_shards = [s for s in remote_shards if s not in synced_shards]
        for sname in new_shards:
            try:
                orch.colab_download_file(SESSION, f"/content/ei_v2_dataset/{sname}", LOCAL_SHARDS / sname)
                synced_shards.add(sname)
            except Exception as exc:
                print(f"[Warn] Shard download deferred ({sname}): {exc}", flush = True)

        print(
            f"[Heartbeat #{poll_idx} {time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"done={done_flag} alive={alive} shards={len(synced_shards)}/{len(remote_shards)}",
            flush = True,
        )
        for l in log_tail[-3:]:
            print("  |", l, flush = True)

        if done_flag:
            break
        if alive == 0:
            full_tail = orch.remote_bash(SESSION, "tail -n 60 /content/stage2ab.log", check = False)
            print("[ERROR] Remote Stage 2A+2B exited without DONE.flag:\n" + full_tail.stdout, flush = True)
            sys.exit(1)

    # Pull all final Stage 2A+2B artifacts locally
    for rpath, lpath in [
        ("/content/ei_v2_dataset/manifest.json", LOCAL_SHARDS / "manifest.json"),
        ("/content/stage2_out/stage2b_gate_results.json", LOCAL_S2 / "stage2b_gate_results.json"),
        ("/content/stage2_out/distill_v2_best.pt", LOCAL_S2 / "distill_v2_best.pt"),
        ("/content/stage2_out/d_v2_cons/search_distill_summary.json", LOCAL_S2 / "d_v2_cons_summary.json"),
        ("/content/stage2_out/d_v2_bal/search_distill_summary.json", LOCAL_S2 / "d_v2_bal_summary.json"),
        ("/content/stage2ab.log", LOCAL_S2 / "stage2ab.log"),
    ]:
        try:
            orch.colab_download_file(SESSION, rpath, lpath)
        except Exception as exc:
            print(f"[Warn] Failed downloading {rpath}: {exc}", flush = True)
    print("[Stage2AB] COMPLETE. Gate summary:", flush = True)
    print((LOCAL_S2 / "stage2b_gate_results.json").read_text(encoding = "utf-8"), flush = True)


if __name__ == "__main__":
    main()
