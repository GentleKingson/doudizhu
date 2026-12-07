#!/usr/bin/env python3
"""CompShare (UCloud) GPU instance start / stop / status CLI.

Uses the official CompShare OpenAPI (`https://api.compshare.cn`) with pure Python
stdlib (zero external dependencies). Credentials are loaded from environment
variables or `~/.config/compshare/config.env` (never stored in the repo).

Examples:
    # Check current status (read-only)
    compshare-ctl status
    compshare-stop --status

    # Start the GPU instance and wait until Running
    compshare-start --wait
    compshare-ctl start --wait

    # Start in low-cost no-GPU mode (A=2c4g, B=8c16g)
    compshare-start --without-gpu A --wait

    # Stop the GPU instance and wait until Stopped
    compshare-stop --wait
    compshare-ctl stop --wait

    # Dry-run without mutating instance state
    compshare-start --dry-run
    compshare-stop --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "compshare" / "config.env"
DEFAULT_BASE_URL = "https://api.compshare.cn"
VALID_ACTIONS = ("start", "stop", "status")


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding = "utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def resolve_setting(
    cli_val: str | None,
    env_key: str,
    file_vals: dict[str, str],
    default: str | None = None,
) -> str | None:
    if cli_val is not None and cli_val != "":
        return cli_val
    env_val = os.environ.get(env_key)
    if env_val:
        return env_val
    file_val = file_vals.get(env_key)
    if file_val:
        return file_val
    return default


def sign_params(params: dict[str, Any], public_key: str, private_key: str) -> dict[str, str]:
    """Compute UCloud/CompShare SHA1 signature per official OpenAPI spec."""
    signed: dict[str, str] = {}
    for k, v in params.items():
        if v is None:
            continue
        if isinstance(v, bool):
            signed[k] = "true" if v else "false"
        else:
            signed[k] = str(v)
    signed["PublicKey"] = public_key
    to_sign = "".join(f"{k}{signed[k]}" for k in sorted(signed.keys())) + private_key
    signed["Signature"] = hashlib.sha1(to_sign.encode("utf-8")).hexdigest()
    return signed


def call_compshare_api(
    params: dict[str, Any],
    *,
    public_key: str,
    private_key: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 20.0,
) -> dict[str, Any]:
    signed = sign_params(params, public_key = public_key, private_key = private_key)
    body = urllib.parse.urlencode(signed).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data = body,
        method = "POST",
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "compshare-ctl/1.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout = timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors = "replace")
        raise RuntimeError(f"HTTP {exc.code} from {base_url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error contacting {base_url}: {exc}") from exc

    data = json.loads(raw)
    ret_code = data.get("RetCode")
    if ret_code != 0:
        raise RuntimeError(
            f"CompShare API error (Action={params.get('Action')}, RetCode={ret_code}): "
            f"{data.get('Message') or data}"
        )
    return data


def describe_instance(
    instance_id: str,
    *,
    public_key: str,
    private_key: str,
    base_url: str,
    project_id: str | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    req: dict[str, Any] = {
        "Action": "DescribeCompShareInstance",
        "UHostIds.0": instance_id,
    }
    if project_id:
        req["ProjectId"] = project_id
    resp = call_compshare_api(
        req,
        public_key = public_key,
        private_key = private_key,
        base_url = base_url,
        timeout = timeout,
    )
    hosts = resp.get("UHostSet") or []
    for host in hosts:
        if host.get("UHostId") == instance_id:
            return host
    raise RuntimeError(f"Instance '{instance_id}' not found in DescribeCompShareInstance response.")


def format_host_summary(host: dict[str, Any]) -> str:
    mem_gib = int(host.get("Memory", 0)) // 1024
    return (
        f"UHostId={host.get('UHostId')} Name={host.get('Name')} State={host.get('State')} "
        f"Region={host.get('Region')} Zone={host.get('Zone')} "
        f"Spec={host.get('GPU')}x{host.get('GpuType')}/{host.get('CPU')}vCPU/{mem_gib}GiB "
        f"ChargeType={host.get('ChargeType')}"
    )


def _infer_default_action(prog_name: str) -> str:
    name = Path(prog_name).name.lower()
    if "start" in name:
        return "start"
    if "stop" in name:
        return "stop"
    return "status"


def _poll_until_state(
    *,
    target_state: str,
    instance_id: str,
    public_key: str,
    private_key: str,
    base_url: str,
    project_id: str | None,
    wait_timeout: float,
    poll_interval: float,
    as_json: bool,
) -> int:
    deadline = time.monotonic() + max(1.0, float(wait_timeout))
    while True:
        cur = describe_instance(
            instance_id,
            public_key = public_key,
            private_key = private_key,
            base_url = base_url,
            project_id = project_id,
        )
        cur_state = str(cur.get("State") or "Unknown")
        if cur_state == target_state:
            if as_json:
                print(json.dumps({"action": target_state.lower(), "UHostId": instance_id, "State": cur_state}, indent = 2))
            else:
                print(f"[{target_state}] {format_host_summary(cur)}")
            return 0
        if time.monotonic() >= deadline:
            print(
                f"[Error] Timed out after {wait_timeout:.0f}s waiting for '{instance_id}' -> {target_state} "
                f"(last state: {cur_state}).",
                file = sys.stderr,
            )
            return 1
        if not as_json:
            print(f"[Waiting] {instance_id} State={cur_state} (target={target_state}) ...", flush = True)
        time.sleep(max(1.0, float(poll_interval)))


def main(argv: list[str] | None = None, *, default_action: str | None = None) -> int:
    inferred = default_action or _infer_default_action(sys.argv[0])
    parser = argparse.ArgumentParser(
        description = "Start, stop, or inspect a CompShare (UCloud) GPU instance via OpenAPI.",
    )
    parser.add_argument(
        "action",
        nargs = "?",
        choices = VALID_ACTIONS,
        default = None,
        help = f"Operation to perform: start | stop | status (default for this command: {inferred}).",
    )
    parser.add_argument(
        "--config",
        type = Path,
        default = DEFAULT_CONFIG_PATH,
        help = f"Path to credentials env file (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument("--instance-id", type = str, default = None, help = "Target UHostId (overrides config/env).")
    parser.add_argument("--region", type = str, default = None, help = "Region (auto-discovered if omitted).")
    parser.add_argument("--zone", type = str, default = None, help = "Zone (auto-discovered if omitted).")
    parser.add_argument("--project-id", type = str, default = None, help = "Optional ProjectId.")
    parser.add_argument("--base-url", type = str, default = None, help = f"API gateway URL (default: {DEFAULT_BASE_URL}).")
    parser.add_argument(
        "--without-gpu",
        dest = "without_gpu_spec",
        choices = ("A", "B"),
        default = None,
        help = "For 'start' only: boot in no-GPU mode (A=2c4g, B=8c16g). Omit for normal GPU boot.",
    )
    parser.add_argument("--status", action = "store_true", help = "Shortcut for 'status' action (read-only).")
    parser.add_argument("--dry-run", action = "store_true", help = "Inspect status and print API params without mutating.")
    parser.add_argument("--wait", action = "store_true", help = "Poll DescribeCompShareInstance until target state is reached.")
    parser.add_argument("--wait-timeout", type = float, default = 300.0, help = "Max seconds to wait with --wait (default: 300).")
    parser.add_argument("--poll-interval", type = float, default = 5.0, help = "Polling interval seconds with --wait (default: 5).")
    parser.add_argument("--json", action = "store_true", help = "Emit machine-readable JSON output.")
    args = parser.parse_args(argv)

    action = "status" if args.status else (args.action or inferred)

    file_vals = load_env_file(args.config)
    public_key = resolve_setting(None, "COMPSHARE_PUBLIC_KEY", file_vals)
    private_key = resolve_setting(None, "COMPSHARE_PRIVATE_KEY", file_vals)
    instance_id = resolve_setting(args.instance_id, "COMPSHARE_INSTANCE_ID", file_vals)
    region = resolve_setting(args.region, "COMPSHARE_REGION", file_vals)
    zone = resolve_setting(args.zone, "COMPSHARE_ZONE", file_vals)
    project_id = resolve_setting(args.project_id, "COMPSHARE_PROJECT_ID", file_vals)
    base_url = resolve_setting(args.base_url, "COMPSHARE_BASE_URL", file_vals, DEFAULT_BASE_URL) or DEFAULT_BASE_URL

    missing = [
        name
        for name, val in [
            ("COMPSHARE_PUBLIC_KEY", public_key),
            ("COMPSHARE_PRIVATE_KEY", private_key),
            ("COMPSHARE_INSTANCE_ID / --instance-id", instance_id),
        ]
        if not val
    ]
    if missing:
        print(f"[Error] Missing required configuration: {', '.join(missing)}", file = sys.stderr)
        print(f"Set them in {args.config} (chmod 600) or environment variables.", file = sys.stderr)
        return 2

    assert public_key and private_key and instance_id

    host = describe_instance(
        instance_id,
        public_key = public_key,
        private_key = private_key,
        base_url = base_url,
        project_id = project_id,
    )
    resolved_region = region or host.get("Region")
    resolved_zone = zone or host.get("Zone")
    state = str(host.get("State") or "Unknown")

    if action == "status":
        if args.json:
            print(json.dumps(host, indent = 2, ensure_ascii = False))
        else:
            print(f"[Status] {format_host_summary(host)}")
        return 0

    if not resolved_region or not resolved_zone:
        print("[Error] Could not resolve Region/Zone from CLI, config, or DescribeCompShareInstance.", file = sys.stderr)
        return 2

    if action == "start":
        api_action = "StartCompShareInstance"
        req_params: dict[str, Any] = {
            "Action": api_action,
            "Region": resolved_region,
            "Zone": resolved_zone,
            "UHostId": instance_id,
        }
        if args.without_gpu_spec:
            req_params["WithoutGpuSpec"] = args.without_gpu_spec
        if project_id:
            req_params["ProjectId"] = project_id
        already_state = "Running"
        transition_state = "Starting"
        required_state = "Stopped"
    else:  # stop
        api_action = "StopCompShareInstance"
        req_params = {
            "Action": api_action,
            "Region": resolved_region,
            "Zone": resolved_zone,
            "UHostId": instance_id,
        }
        if project_id:
            req_params["ProjectId"] = project_id
        already_state = "Stopped"
        transition_state = "Stopping"
        required_state = "Running"

    if args.dry_run:
        out = {
            "dry_run": True,
            "action": action,
            "current_state": state,
            "endpoint": base_url,
            "request_params": req_params,
        }
        if args.json:
            print(json.dumps(out, indent = 2, ensure_ascii = False))
        else:
            print(f"[DryRun] Current: {format_host_summary(host)}")
            print(f"[DryRun] Would POST {base_url} with {json.dumps(req_params, ensure_ascii = False)}")
        return 0

    if state == already_state:
        if args.json:
            print(json.dumps({"action": "noop", "reason": f"already_{already_state.lower()}", "UHostId": instance_id, "State": state}))
        else:
            print(f"[Noop] Instance already {already_state}: {format_host_summary(host)}")
        return 0

    if state == transition_state:
        if not args.json:
            print(f"[Info] Instance is already {transition_state}: {format_host_summary(host)}")
    elif state != required_state:
        print(
            f"[Error] Instance '{instance_id}' is in state '{state}' "
            f"(CompShare only allows '{api_action}' from '{required_state}' state).",
            file = sys.stderr,
        )
        return 1
    else:
        resp = call_compshare_api(
            req_params,
            public_key = public_key,
            private_key = private_key,
            base_url = base_url,
        )
        if not args.json:
            extra = f", WithoutGpuSpec={args.without_gpu_spec}" if args.without_gpu_spec and action == "start" else ""
            print(
                f"[{action.capitalize()}Sent] {api_action} accepted for "
                f"{resp.get('UHostId', instance_id)} ({resolved_region}/{resolved_zone}{extra})."
            )
        elif not args.wait:
            print(json.dumps({"action": f"{action}_sent", "response": resp}, indent = 2, ensure_ascii = False))

    if args.wait:
        return _poll_until_state(
            target_state = already_state,
            instance_id = instance_id,
            public_key = public_key,
            private_key = private_key,
            base_url = base_url,
            project_id = project_id,
            wait_timeout = args.wait_timeout,
            poll_interval = args.poll_interval,
            as_json = args.json,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
