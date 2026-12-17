#!/usr/bin/env python3
"""Heartbeat-protected Stage 2E driver: Warm-Start Yomi 2.1 -> Yomi 2.2 on L4_V2 + 6-Gate Audit."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpu_orchestrator as orch

SESSION = "ddz-v2-run"
LOCAL_ROOT = Path("runs/release_7tier_v2")
LOCAL_S2E = LOCAL_ROOT / "stage2e"


def ensure_session_ready() -> None:
    chk = orch.remote_bash(
        SESSION,
        "test -f /content/stage2c_out/l4_v2_best.pt && test -f /content/ckpts/yomi_v21_p2b_champ.pt && echo READY || echo NEED_SYNC",
        check = False,
    )
    if "READY" not in chk.stdout:
        orch.sync_code_to_colab(SESSION)
        orch.setup_remote_tpu_env(SESSION, force = False)
        orch.remote_bash(SESSION, "mkdir -p /content/ckpts /content/stage2c_out /content/stage2e_yomi /content/stage2e_out /content/tpu_compile_cache")
        for src, dst in [
            ("runs/compshare_4x4090_p2b_yomi21_release/yomi_v21_p2b_champ.pt", "/content/ckpts/yomi_v21_p2b_champ.pt"),
            ("runs/release_7tier_v2/stage2c/l4_v2_best.pt", "/content/stage2c_out/l4_v2_best.pt"),
        ]:
            orch.colab_upload_file(SESSION, Path(src), dst)
    else:
        orch.remote_bash(SESSION, "mkdir -p /content/stage2e_yomi /content/stage2e_out /content/tpu_compile_cache")
    print("[Stage2E] Session ready.", flush = True)


def build_remote_script(total_iters: int = 4001, max_hours: float = 1.2) -> str:
    tpl = r"""#!/usr/bin/env bash
set -euo pipefail
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
export OMP_NUM_THREADS=16
export WANDB_DISABLED=true
cd /content/doudizhu
mkdir -p /content/stage2e_yomi /content/stage2e_out

# Reset iteration=1 on Yomi 2.1 checkpoint for fresh WSD warm-start refresh on L4_V2 distribution
python3 - <<'PY_PREP'
import torch
d = torch.load("/content/ckpts/yomi_v21_p2b_champ.pt", map_location="cpu", weights_only=False)
d["iteration"] = 1
torch.save(d, "/content/stage2e_out/yomi_v21_init.pt")
print("[Stage2E Prep] Wrote /content/stage2e_out/yomi_v21_init.pt (iter=1)", flush=True)
PY_PREP

if [ ! -f /content/stage2e_out/audit_yomi21_on_l4v2.json ]; then
  echo "=== [$(date -u +%FT%TZ)] Stage 2E-0: Baseline Audit Yomi 2.1 on L4_V2 ==="
  python3 scripts/audit_yomi2.py \
    --belief-checkpoint /content/ckpts/yomi_v21_p2b_champ.pt \
    --policy-checkpoint /content/stage2c_out/l4_v2_best.pt \
    --device tpu --seed 20268888 --num-infosets 256 --num-samples 16 --val-batches 10 \
    --output-json /content/stage2e_out/audit_yomi21_on_l4v2.json
fi

echo "=== [$(date -u +%FT%TZ)] Stage 2E-1: Warm-Start Refresh Yomi 2.2 (__TOTAL_ITERS__ iters, max=__MAX_HOURS__h) ==="
python3 -m yomi.train \
  --game-name doudizhu \
  --device tpu \
  --policy-checkpoint-path /content/stage2c_out/l4_v2_best.pt \
  --resume-from /content/stage2e_out/yomi_v21_init.pt \
  --no-resume-optimizer \
  --model.architecture v1.3 \
  --model.history-dim 256 \
  --model.decoder-layers 6 \
  --model.decoder-heads 8 \
  --model.belief-layers 2 \
  --model.enable-reward-to-go-head \
  --amp-dtype bf16 \
  --optimizer.muon-cast-dtype bf16 \
  --use-compile \
  --compile-policy \
  --no-compile-dynamic-shapes \
  --rollout-batch-size 64 \
  --collect-interval 177 \
  --rollout-temperature 0.0 \
  --base-lr 1.5e-4 \
  --lr-stable-fraction 0.75 \
  --reward-to-go-loss-weight 1.0 \
  --total-iterations __TOTAL_ITERS__ \
  --max-train-hours __MAX_HOURS__ \
  --checkpoint-interval 1000 \
  --validation-interval 500 \
  --max-checkpoints-to-keep 0 \
  --run-name yomi_v22_l4v2_refresh \
  --logging-dir /content/stage2e_yomi \
  --seed 20261218

echo "=== [$(date -u +%FT%TZ)] Stage 2E-2: Audit Yomi 2.2 Candidate & Select Best ==="
python3 - <<'PY_PICK'
import json, re, shutil, subprocess, sys
from pathlib import Path

ckpt_dir = Path("/content/stage2e_yomi/checkpoints")
out_dir = Path("/content/stage2e_out")

def ckpt_iter(p: Path) -> int:
    m = re.search(r"(\d+)", p.stem)
    return int(m.group(1)) if m else -1

ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"), key=ckpt_iter)
if not ckpts:
    raise RuntimeError(f"No Yomi checkpoints found in {ckpt_dir}")
latest = ckpts[-1]
print(f"[Stage2E] Auditing latest Yomi 2.2 checkpoint: {latest.name}", flush=True)

audit_v22_path = out_dir / "audit_yomi22_on_l4v2.json"
subprocess.run(
    [
        sys.executable, "scripts/audit_yomi2.py",
        "--belief-checkpoint", str(latest),
        "--policy-checkpoint", "/content/stage2c_out/l4_v2_best.pt",
        "--device", "tpu", "--seed", "20268888", "--num-infosets", "256",
        "--num-samples", "16", "--val-batches", "10",
        "--output-json", str(audit_v22_path),
    ],
    check=True,
)

a21 = json.loads((out_dir / "audit_yomi21_on_l4v2.json").read_text())
a22 = json.loads(audit_v22_path.read_text())
nll21 = float(a21["heldout_validation"]["fp32"]["belief_loss"])
nll22 = float(a22["heldout_validation"]["fp32"]["belief_loss"])
acc21 = float(a21["heldout_validation"]["fp32"]["token_accuracy"])
acc22 = float(a22["heldout_validation"]["fp32"]["token_accuracy"])
ok22 = bool(a22["all_gates_passed"])

promoted = ok22 and (nll22 <= nll21)
src = latest if promoted else Path("/content/ckpts/yomi_v21_p2b_champ.pt")
shutil.copy2(str(src), str(out_dir / "yomi_v22_best.pt"))
summary = {
    "promoted_yomi22": promoted,
    "adopted_source": str(src),
    "yomi21_val_nll": nll21,
    "yomi22_val_nll": nll22,
    "yomi21_token_acc": acc21,
    "yomi22_token_acc": acc22,
    "yomi22_all_gates_passed": ok22,
}
(out_dir / "stage2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("[Stage2E SUMMARY]", json.dumps(summary, indent=2), flush=True)
PY_PICK

echo "STAGE2E_ALL_DONE" > /content/stage2e_out/DONE.flag
echo "=== [$(date -u +%FT%TZ)] STAGE2E_ALL_DONE ==="
"""
    return (
        tpl.replace("__TOTAL_ITERS__", str(int(total_iters)))
        .replace("__MAX_HOURS__", str(float(max_hours)))
    )


def main() -> None:
    LOCAL_S2E.mkdir(parents = True, exist_ok = True)
    ensure_session_ready()
    script_text = build_remote_script(total_iters = 4001, max_hours = 1.2)
    orch.remote_exec_py(
        SESSION,
        f"from pathlib import Path; Path('/content/run_stage2e.sh').write_text({script_text!r}, encoding='utf-8')",
    )
    proc = orch.remote_exec_py(
        SESSION,
        (
            "import os, subprocess\n"
            "from pathlib import Path\n"
            "Path('/content/stage2e_out/DONE.flag').unlink(missing_ok=True)\n"
            "os.chmod('/content/run_stage2e.sh', 0o755)\n"
            "logf = open('/content/stage2e.log', 'wb')\n"
            "p = subprocess.Popen(['bash', '/content/run_stage2e.sh'], stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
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
            done_flag=0; [ -f /content/stage2e_out/DONE.flag ] && done_flag=1 || true
            alive=$(ps -ef | grep -E "run_stage2e|yomi.train|audit_yomi2|PY_PICK" | grep -v grep | wc -l || true)
            echo "DONE=${done_flag} ALIVE=${alive}"
            echo "---LOG---"
            tail -n 6 /content/stage2e.log 2>/dev/null || true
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
            f"[S2E Heartbeat #{poll_idx} {time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"done={done_flag} alive={alive}",
            flush = True,
        )
        for l in log_tail[-3:]:
            print("  |", l, flush = True)

        if done_flag:
            break
        if alive == 0:
            full_tail = orch.remote_bash(SESSION, "tail -n 60 /content/stage2e.log", check = False)
            print("[ERROR] Remote Stage 2E exited without DONE.flag:\n" + full_tail.stdout, flush = True)
            sys.exit(1)

    for rpath, lpath in [
        ("/content/stage2e_out/stage2e_summary.json", LOCAL_S2E / "stage2e_summary.json"),
        ("/content/stage2e_out/audit_yomi21_on_l4v2.json", LOCAL_S2E / "audit_yomi21_on_l4v2.json"),
        ("/content/stage2e_out/audit_yomi22_on_l4v2.json", LOCAL_S2E / "audit_yomi22_on_l4v2.json"),
        ("/content/stage2e_out/yomi_v22_best.pt", LOCAL_S2E / "yomi_v22_best.pt"),
        ("/content/stage2e.log", LOCAL_S2E / "stage2e.log"),
    ]:
        try:
            orch.colab_download_file(SESSION, rpath, lpath)
        except Exception as exc:
            print(f"[Warn] Failed downloading {rpath}: {exc}", flush = True)
    print("[Stage2E] COMPLETE. Summary:", flush = True)
    print((LOCAL_S2E / "stage2e_summary.json").read_text(encoding = "utf-8"), flush = True)


if __name__ == "__main__":
    main()
