#!/usr/bin/env python3
"""NCCL 4x4090 communication matrix benchmark and container SHM/P2P diagnostics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def _run_worker(args: argparse.Namespace) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend = "nccl", init_method = "env://")

    sizes = [
        ("agent_30m_fp32", 7_864_320, torch.float32),      # 30.0 MiB
        ("critic_61m_fp32", 15_990_784, torch.float32),    # 61.0 MiB
        ("full_91m_fp32", 23_855_104, torch.float32),      # 91.0 MiB
        ("full_45m_bf16", 23_855_104, torch.bfloat16),     # 45.5 MiB
        ("small_1m_fp32", 262_144, torch.float32),         # 1.0 MiB
    ]
    results: dict[str, Any] = {
        "world_size": world_size,
        "torch_version": torch.__version__,
        "nccl_version": ".".join(str(x) for x in torch.cuda.nccl.version()),
        "all_reduce": {},
        "ddp_buckets": {},
    }

    for label, numel, dtype in sizes:
        tensor = torch.ones(numel, dtype = dtype, device = device) * (rank + 1.0)
        # Warmup
        for _ in range(5):
            dist.all_reduce(tensor, op = dist.ReduceOp.SUM)
        torch.cuda.synchronize(device)
        dist.barrier()

        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(tensor, op = dist.ReduceOp.SUM)
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) / iters
        nbytes = numel * tensor.element_size()
        algbw_gbps = (nbytes / dt) / 1e9
        busbw_gbps = algbw_gbps * (2.0 * (world_size - 1) / world_size)
        results["all_reduce"][label] = {
            "mib": round(nbytes / (1024 * 1024), 2),
            "avg_ms": round(dt * 1000.0, 3),
            "algbw_gbps": round(algbw_gbps, 3),
            "busbw_gbps": round(busbw_gbps, 3),
        }

    # Test DDP backward sync with different bucket_cap_mb & gradient_as_bucket_view
    if args.test_ddp_buckets:
        for cap_mb in (25, 50, 100):
            for gav in (False, True):
                # ~22.8M params MLP approximating Agent+Critic parameter volume
                model = torch.nn.Sequential(
                    torch.nn.Linear(1024, 4096),
                    torch.nn.SiLU(),
                    torch.nn.Linear(4096, 4096),
                    torch.nn.SiLU(),
                    torch.nn.Linear(4096, 512),
                ).to(device)
                ddp = DDP(
                    model,
                    device_ids = [local_rank],
                    output_device = device,
                    bucket_cap_mb = cap_mb,
                    gradient_as_bucket_view = gav,
                )
                x = torch.randn(32, 1024, device = device)
                for _ in range(3):
                    ddp.zero_grad(set_to_none = True)
                    ddp(x).sum().backward()
                torch.cuda.synchronize(device)
                dist.barrier()
                iters = 15
                t0 = time.perf_counter()
                for _ in range(iters):
                    ddp.zero_grad(set_to_none = True)
                    ddp(x).sum().backward()
                torch.cuda.synchronize(device)
                dt = (time.perf_counter() - t0) / iters
                key = f"cap{cap_mb}_gav{int(gav)}"
                results["ddp_buckets"][key] = {"avg_ms": round(dt * 1000.0, 3)}
                del ddp, model
                torch.cuda.empty_cache()

    if rank == 0 and args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent = 2) + "\n", encoding = "utf-8")

    dist.barrier()
    dist.destroy_process_group()


def _run_matrix(args: argparse.Namespace) -> None:
    if args.shm_followup:
        configs: list[tuple[str, dict[str, str], bool]] = [
            ("cumem0_only", {"NCCL_CUMEM_ENABLE": "0", "NCCL_IB_DISABLE": "1"}, True),
            ("cumem0_p2p0", {"NCCL_CUMEM_ENABLE": "0", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1"}, True),
            ("cumem0_p2p0_nvls0", {"NCCL_CUMEM_ENABLE": "0", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_NVLS_ENABLE": "0"}, True),
            ("cumem0_p2p0_ring", {"NCCL_CUMEM_ENABLE": "0", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_ALGO": "Ring"}, False),
            ("cumem0_p2p0_tree", {"NCCL_CUMEM_ENABLE": "0", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_ALGO": "Tree"}, False),
            ("cumem0_p2p0_buf8m", {"NCCL_CUMEM_ENABLE": "0", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_BUFFSIZE": "8388608"}, False),
            ("cumem0_p2p0_buf16m", {"NCCL_CUMEM_ENABLE": "0", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_BUFFSIZE": "16777216"}, False),
            ("cumem0_p2p0_cudamemcpy", {"NCCL_CUMEM_ENABLE": "0", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SHM_USE_CUDA_MEMCPY": "1"}, False),
            ("cumem0_p2p0_ce", {"NCCL_CUMEM_ENABLE": "0", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SHM_MEMCPY_MODE": "1"}, False),
            ("cumem0_p2p0_lo", {"NCCL_CUMEM_ENABLE": "0", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo"}, True),
        ]
    else:
        configs = [
        ("default_debug", {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,SHM,P2P,NET"}, False),
        ("p2p_off_keep_shm", {"NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_DEBUG": "WARN"}, False),
        ("p2p_off_shm_cudamemcpy", {"NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SHM_USE_CUDA_MEMCPY": "1", "NCCL_DEBUG": "WARN"}, False),
        ("p2p_off_cumem0_keep_shm", {"NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_CUMEM_ENABLE": "0", "NCCL_NVLS_ENABLE": "0", "NCCL_DEBUG": "WARN"}, False),
        ("shm_off_p2p_on", {"NCCL_SHM_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_DEBUG": "WARN"}, False),
        ("shm_off_p2p_sys", {"NCCL_SHM_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_P2P_LEVEL": "SYS", "NCCL_DEBUG": "WARN"}, False),
        ("socket_baseline", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1"}, True),
        ("socket_lo", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo"}, True),
        ("socket_lo_ring", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo", "NCCL_ALGO": "Ring"}, False),
        ("socket_lo_tree", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo", "NCCL_ALGO": "Tree"}, False),
        ("socket_lo_4x4", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo", "NCCL_NSOCKS_PERTHREAD": "4", "NCCL_SOCKET_NTHREADS": "4"}, True),
        ("socket_lo_8x4", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo", "NCCL_NSOCKS_PERTHREAD": "8", "NCCL_SOCKET_NTHREADS": "4"}, False),
        ("socket_lo_4x4_buf8m", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo", "NCCL_NSOCKS_PERTHREAD": "4", "NCCL_SOCKET_NTHREADS": "4", "NCCL_BUFFSIZE": "8388608"}, False),
        ("socket_lo_4x4_buf16m", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo", "NCCL_NSOCKS_PERTHREAD": "4", "NCCL_SOCKET_NTHREADS": "4", "NCCL_BUFFSIZE": "16777216"}, False),
        ("socket_eth0_4x4", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "eth0", "NCCL_NSOCKS_PERTHREAD": "4", "NCCL_SOCKET_NTHREADS": "4"}, False),
        ("socket_lo_4x4_ring", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo", "NCCL_NSOCKS_PERTHREAD": "4", "NCCL_SOCKET_NTHREADS": "4", "NCCL_ALGO": "Ring"}, False),
        ("socket_lo_4x4_tree", {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo", "NCCL_NSOCKS_PERTHREAD": "4", "NCCL_SOCKET_NTHREADS": "4", "NCCL_ALGO": "Tree"}, False),
    ]

    torchrun_bin = str(Path(sys.executable).parent / "torchrun")
    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents = True, exist_ok = True)
    summary: list[dict[str, Any]] = []

    for idx, (name, extra_env, test_buckets) in enumerate(configs):
        out_path = tmp_dir / f"nccl_{name}.json"
        if out_path.exists():
            out_path.unlink()
        env = os.environ.copy()
        for k in list(env.keys()):
            if k.startswith("NCCL_"):
                env.pop(k, None)
        env.update(extra_env)
        env["OMP_NUM_THREADS"] = "4"
        cmd = [
            torchrun_bin,
            "--standalone",
            f"--nproc_per_node={args.nproc}",
            str(Path(__file__).resolve()),
            "--worker",
            "--out-json",
            str(out_path),
        ]
        if test_buckets:
            cmd.append("--test-ddp-buckets")

        print(f"[{idx+1}/{len(configs)}] Testing {name}: {extra_env}", flush = True)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                env = env,
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 45,
                check = False,
            )
            elapsed = time.perf_counter() - t0
            if proc.returncode == 0 and out_path.exists():
                data = json.loads(out_path.read_text(encoding = "utf-8"))
                ar91 = data["all_reduce"]["full_91m_fp32"]
                ar45 = data["all_reduce"]["full_45m_bf16"]
                print(
                    f"  -> OK ({elapsed:.1f}s) | 91MiB FP32: {ar91['avg_ms']:.2f}ms ({ar91['busbw_gbps']:.2f} GB/s) "
                    f"| 45MiB BF16: {ar45['avg_ms']:.2f}ms ({ar45['busbw_gbps']:.2f} GB/s)",
                    flush = True,
                )
                summary.append({
                    "name": name,
                    "env": extra_env,
                    "status": "ok",
                    "elapsed_sec": round(elapsed, 2),
                    "metrics": data,
                })
            else:
                tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-1800:]
                print(f"  -> FAIL (rc={proc.returncode}, {elapsed:.1f}s): {tail[-240:]}", flush = True)
                summary.append({
                    "name": name,
                    "env": extra_env,
                    "status": "failed",
                    "returncode": int(proc.returncode),
                    "elapsed_sec": round(elapsed, 2),
                    "error_tail": tail,
                })
        except subprocess.TimeoutExpired:
            print(f"  -> TIMEOUT (45s)", flush = True)
            summary.append({
                "name": name,
                "env": extra_env,
                "status": "timeout",
                "elapsed_sec": 45.0,
            })

    out_report = Path(args.out_json)
    out_report.parent.mkdir(parents = True, exist_ok = True)
    out_report.write_text(json.dumps({"results": summary}, indent = 2) + "\n", encoding = "utf-8")
    print(f"\nSaved NCCL matrix report to {out_report}", flush = True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action = "store_true")
    parser.add_argument("--shm-followup", action = "store_true")
    parser.add_argument("--test-ddp-buckets", action = "store_true")
    parser.add_argument("--nproc", type = int, default = 4)
    parser.add_argument("--tmp-dir", type = str, default = "/dev/shm/doudizhu_perf_tmp/nccl")
    parser.add_argument("--out-json", type = str, default = "/dev/shm/doudizhu_perf_tmp/nccl_matrix.json")
    args = parser.parse_args()
    if args.worker:
        _run_worker(args)
    else:
        _run_matrix(args)


if __name__ == "__main__":
    main()
