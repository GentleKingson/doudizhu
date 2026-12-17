#!/usr/bin/env python3
"""Contents-API watcher for live Stage 2A+2B on ddz-v2-run (zero IPython kernel interference)."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

SESSION = "ddz-v2-run"
COLAB_BIN = str(Path.home() / ".local/bin/colab")
LOCAL_ROOT = Path("runs/release_7tier_v2")
LOCAL_SHARDS = LOCAL_ROOT / "ei_v2_dataset"
LOCAL_S2 = LOCAL_ROOT / "stage2ab"


def colab_ls(remote_dir: str) -> list[str]:
    p = subprocess.run(
        [COLAB_BIN, "ls", "-s", SESSION, remote_dir],
        capture_output = True,
        text = True,
        timeout = 90,
    )
    if p.returncode != 0:
        return []
    names: list[str] = []
    for ln in p.stdout.splitlines():
        s = ln.strip()
        if not s or s.startswith("[colab]") or s.startswith("Name") or s.startswith("─"):
            continue
        # Extract last whitespace-delimited token or filename token matching shard / flag / json / pt
        toks = re.findall(r"[A-Za-z0-9_.\-]+\.(?:pt|json|flag|log)", s)
        for t in toks:
            names.append(t)
    return sorted(set(names))


def colab_download(remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents = True, exist_ok = True)
    p = subprocess.run(
        [COLAB_BIN, "download", "-s", SESSION, remote_path, str(local_path)],
        capture_output = True,
        text = True,
        timeout = 180,
    )
    return p.returncode == 0


def main() -> None:
    LOCAL_SHARDS.mkdir(parents = True, exist_ok = True)
    LOCAL_S2.mkdir(parents = True, exist_ok = True)
    synced_shards: set[str] = {p.name for p in LOCAL_SHARDS.glob("shard*.pt")}
    log_local = LOCAL_S2 / "stage2ab.log"
    last_log_size = -1
    stale_polls = 0
    poll_idx = 0

    while True:
        poll_idx += 1
        ok_log = colab_download("/content/stage2ab.log", log_local)
        log_text = log_local.read_text(encoding = "utf-8", errors = "replace") if (ok_log and log_local.exists()) else ""
        log_size = len(log_text)
        if log_size == last_log_size:
            stale_polls += 1
        else:
            stale_polls = 0
            last_log_size = log_size

        remote_shards = [n for n in colab_ls("/content/ei_v2_dataset") if n.startswith("shard") and n.endswith(".pt")]
        # Download all shards except potentially the very newest if export is still running?
        # export_search_teacher_dataset writes each shard atomically via torch.save on flush, so download any new shard.
        for sname in remote_shards:
            if sname not in synced_shards:
                if colab_download(f"/content/ei_v2_dataset/{sname}", LOCAL_SHARDS / sname):
                    synced_shards.add(sname)

        out_files = colab_ls("/content/stage2_out")
        done_flag = ("DONE.flag" in out_files) or ("STAGE2AB_ALL_DONE" in log_text)
        tail_lines = [ln for ln in log_text.splitlines() if ln.strip()][-4:]

        print(
            f"[Watch2AB #{poll_idx} {time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"done={done_flag} shards={len(synced_shards)}/{len(remote_shards)} log_bytes={log_size} stale={stale_polls}",
            flush = True,
        )
        for l in tail_lines[-3:]:
            print("  |", l, flush = True)

        if done_flag:
            break
        if "Traceback (most recent call last)" in log_text and stale_polls >= 2:
            print("[ERROR] Stage 2A+2B hit traceback and stopped:\n" + "\n".join(log_text.splitlines()[-40:]), flush = True)
            sys.exit(1)
        if stale_polls >= 8:
            print("[ERROR] Stage 2A+2B log stale for 32+ minutes:\n" + "\n".join(log_text.splitlines()[-40:]), flush = True)
            sys.exit(1)

        time.sleep(240)

    # Download any remaining shards + all Stage 2B outputs
    for sname in [n for n in colab_ls("/content/ei_v2_dataset") if n.startswith("shard") and n.endswith(".pt")]:
        if sname not in synced_shards:
            if colab_download(f"/content/ei_v2_dataset/{sname}", LOCAL_SHARDS / sname):
                synced_shards.add(sname)

    for rpath, lpath in [
        ("/content/ei_v2_dataset/manifest.json", LOCAL_SHARDS / "manifest.json"),
        ("/content/stage2_out/stage2b_gate_results.json", LOCAL_S2 / "stage2b_gate_results.json"),
        ("/content/stage2_out/distill_v2_best.pt", LOCAL_S2 / "distill_v2_best.pt"),
        ("/content/stage2_out/d_v2_cons/search_distill_summary.json", LOCAL_S2 / "d_v2_cons_summary.json"),
        ("/content/stage2_out/d_v2_bal/search_distill_summary.json", LOCAL_S2 / "d_v2_bal_summary.json"),
        ("/content/stage2ab.log", LOCAL_S2 / "stage2ab.log"),
    ]:
        ok = colab_download(rpath, lpath)
        print(f"[Download] {rpath} -> {lpath.name}: {'OK' if ok else 'MISS'}", flush = True)

    gate_file = LOCAL_S2 / "stage2b_gate_results.json"
    if gate_file.exists():
        print("[Stage2AB COMPLETE] Gate summary:", flush = True)
        print(gate_file.read_text(encoding = "utf-8"), flush = True)
    else:
        print("[ERROR] Missing stage2b_gate_results.json after DONE.flag!", flush = True)
        sys.exit(1)


if __name__ == "__main__":
    main()
