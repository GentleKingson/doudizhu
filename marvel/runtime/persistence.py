"""Local hot-path checkpoint metadata, signal-safe auto-save, and versioned Google Drive sync.

Google Drive operations strictly invoke the bare ``gdrive`` CLI under the ``readonly``
and ``mutate`` namespaces per Antigravity's ``gdrive`` skill specification.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Any, Mapping

_CKPT_STEP_RE = re.compile(r"^ckpt_(\d+)\.pt$")


def compute_file_hashes(path: Path, *, chunk_size: int = 4 * 1024 * 1024) -> dict[str, Any]:
    """Return byte size, SHA-256, and MD5 hex digests for *path*."""
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            size += len(chunk)
            sha256.update(chunk)
            md5.update(chunk)
    return {
        "size_bytes": size,
        "sha256": sha256.hexdigest(),
        "md5": md5.hexdigest(),
    }


def write_latest_checkpoint_pointer(
    checkpoint_dir: Path,
    *,
    checkpoint_path: Path,
    iteration: int,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write ``latest_checkpoint.json`` alongside saved checkpoints."""
    hashes = compute_file_hashes(checkpoint_path)
    payload: dict[str, Any] = {
        "iteration": int(iteration),
        "filename": checkpoint_path.name,
        "path": str(checkpoint_path.resolve()),
        "saved_at_unix": time.time(),
        **hashes,
    }
    if extra:
        payload.update(dict(extra))
    pointer_path = checkpoint_dir / "latest_checkpoint.json"
    tmp_path = pointer_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent = 2) + "\n", encoding = "utf-8")
    tmp_path.replace(pointer_path)
    return pointer_path


def find_latest_local_checkpoint(checkpoint_dir: Path) -> Path | None:
    """Locate the highest-iteration valid checkpoint file in *checkpoint_dir*."""
    pointer = checkpoint_dir / "latest_checkpoint.json"
    if pointer.exists():
        try:
            meta = json.loads(pointer.read_text(encoding = "utf-8"))
            cand = checkpoint_dir / str(meta.get("filename", ""))
            if cand.exists():
                expected_sha = meta.get("sha256")
                if not expected_sha or compute_file_hashes(cand)["sha256"] == expected_sha:
                    return cand
        except Exception:
            pass

    pattern = re.compile(r"^ckpt_(\d+)\.pt$")
    best_iter = -1
    best_path: Path | None = None
    if checkpoint_dir.exists():
        for entry in checkpoint_dir.iterdir():
            match = pattern.match(entry.name)
            if match is None or not entry.is_file():
                continue
            step = int(match.group(1))
            if step > best_iter:
                best_iter = step
                best_path = entry
    return best_path


class GracefulStopGuard:
    """Catch SIGTERM/SIGINT so training loops can flush an emergency checkpoint before exit."""

    def __init__(self) -> None:
        self.stop_requested = False
        self.received_signal: int | None = None
        self._prev_handlers: dict[int, Any] = {}

    def _handle(self, signum: int, _frame: Any) -> None:
        self.stop_requested = True
        self.received_signal = int(signum)

    def __enter__(self) -> "GracefulStopGuard":
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle)
            except (ValueError, OSError):
                # Non-main thread: cannot register signal handlers.
                pass
        return self

    def __exit__(self, *_exc: Any) -> None:
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()


@dataclass(frozen = True)
class DriveExperimentLayout:
    experiment_id: str
    root_folder_id: str
    experiment_folder_id: str
    checkpoints_folder_id: str
    logs_folder_id: str
    evals_folder_id: str


class GDriveExperimentStore:
    """Versioned experiment artifact store backed by the installed ``gdrive`` CLI."""

    def __init__(self, *, root_folder_name: str = "doudizhu", root_folder_id: str | None = None) -> None:
        self.root_folder_name = str(root_folder_name)
        self._root_folder_id = root_folder_id
        self._folder_cache: dict[str, dict[str, dict[str, Any]]] = {}

    @staticmethod
    def _parse_stdout(text: str) -> Any:
        stripped = text.strip()
        if not stripped:
            return {}
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            # `gdrive mutate mkdir/upload/update` may emit plain text even with `--json`, e.g.:
            #   Created folder: checkpoints (ID: 13ZkM3u7dVAH9-2L-T7fKGP6ctnaGYBPR)
            #   Uploaded: ckpt_3.pt (ID: 1u1jv5ZaSyne0mjatlmbBgZQaJzH__di-)
            id_match = re.search(r"\(ID:\s*([A-Za-z0-9_-]+)\)", stripped)
            if id_match is not None:
                return {"id": id_match.group(1), "raw": stripped}
            return {"raw": stripped}

    @staticmethod
    def _run_gdrive(args: list[str], *, expect_json: bool = True, max_retries: int = 6) -> Any:
        import time as _time

        cmd = ["gdrive", *args]
        if expect_json and "--json" not in cmd:
            cmd.append("--json")
        last_proc = None
        for attempt in range(max_retries + 1):
            proc = subprocess.run(
                cmd,
                capture_output = True,
                text = True,
                check = False,
            )
            last_proc = proc
            if proc.returncode == 0:
                if not expect_json:
                    return proc.stdout.strip()
                return GDriveExperimentStore._parse_stdout(proc.stdout)
            err_lower = (proc.stderr + " " + proc.stdout).lower()
            transient = any(
                tok in err_lower
                for tok in (
                    "ratelimitexceeded",
                    "rate_limit_exceeded",
                    "quota exceeded",
                    "429",
                    "500",
                    "502",
                    "503",
                    "backenderror",
                    "i/o timeout",
                    "timeout",
                    "connection reset",
                    "temporary failure",
                )
            )
            if transient and attempt < max_retries:
                delay = min(65.0, 5.0 * (2**attempt))
                print(
                    f"[Drive] Transient API error (attempt {attempt + 1}/{max_retries + 1}); "
                    f"retrying in {delay:.0f}s...",
                    flush = True,
                )
                _time.sleep(delay)
                continue
            break
        assert last_proc is not None
        raise RuntimeError(
            f"gdrive command failed (rc={last_proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {last_proc.stdout}\nstderr: {last_proc.stderr}"
        )

    @staticmethod
    def _extract_items(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [dict(item) for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in ("files", "items", "results", "data"):
                val = payload.get(key)
                if isinstance(val, list):
                    return [dict(item) for item in val if isinstance(item, dict)]
            if "id" in payload:
                return [dict(payload)]
        return []

    def resolve_root_folder(self) -> str:
        if self._root_folder_id:
            return self._root_folder_id
        res = self._run_gdrive(
            ["readonly", "search", "--name-exact", self.root_folder_name, "--type", "folder"]
        )
        items = self._extract_items(res)
        for item in items:
            if str(item.get("name", "")) == self.root_folder_name and not item.get("trashed", False):
                self._root_folder_id = str(item["id"])
                return self._root_folder_id
        created = self._run_gdrive(["mutate", "mkdir", self.root_folder_name])
        created_items = self._extract_items(created)
        if not created_items or "id" not in created_items[0]:
            raise RuntimeError(f"Failed to create Drive root folder '{self.root_folder_name}': {created}")
        self._root_folder_id = str(created_items[0]["id"])
        return self._root_folder_id

    def list_folder(self, folder_id: str, *, refresh: bool = False) -> list[dict[str, Any]]:
        if not refresh and folder_id in self._folder_cache:
            return list(self._folder_cache[folder_id].values())
        res = self._run_gdrive(["readonly", "ls", folder_id, "--max", "0"])
        items = [item for item in self._extract_items(res) if not item.get("trashed", False)]
        self._folder_cache[folder_id] = {str(item.get("name", "")): item for item in items if item.get("name")}
        return items

    def _find_child(self, parent_id: str, name: str, *, refresh: bool = False) -> dict[str, Any] | None:
        if not refresh and parent_id in self._folder_cache:
            return self._folder_cache[parent_id].get(name)
        self.list_folder(parent_id, refresh = True)
        return self._folder_cache.get(parent_id, {}).get(name)

    def ensure_subfolder(self, parent_id: str, name: str) -> str:
        existing = self._find_child(parent_id, name)
        if existing is not None:
            return str(existing["id"])
        res = self._run_gdrive(["mutate", "mkdir", name, "--parent", parent_id])
        items = self._extract_items(res)
        if not items or "id" not in items[0]:
            raise RuntimeError(f"Failed to create Drive folder '{name}' under {parent_id}: {res}")
        folder_id = str(items[0]["id"])
        self._folder_cache.setdefault(parent_id, {})[name] = {"id": folder_id, "name": name}
        self._folder_cache.setdefault(folder_id, {})
        return folder_id

    def next_experiment_id(self, *, prefix: str = "tpu_v6e1_exp", label: str = "") -> str:
        root_id = self.resolve_root_folder()
        existing_names = {str(item.get("name", "")) for item in self.list_folder(root_id)}
        pattern = re.compile(rf"^{re.escape(prefix)}(\d+)(?:_.*)?$")
        max_num = 0
        for name in existing_names:
            match = pattern.match(name)
            if match:
                max_num = max(max_num, int(match.group(1)))
        next_num = max_num + 1
        suffix = f"_{label}" if label else ""
        candidate = f"{prefix}{next_num:03d}{suffix}"
        while candidate in existing_names:
            next_num += 1
            candidate = f"{prefix}{next_num:03d}{suffix}"
        return candidate

    def create_experiment(
        self,
        *,
        experiment_id: str | None = None,
        prefix: str = "tpu_v6e1_exp",
        label: str = "",
    ) -> DriveExperimentLayout:
        """Create a brand-new versioned experiment directory tree without overwriting existing ones."""
        root_id = self.resolve_root_folder()
        exp_id = experiment_id or self.next_experiment_id(prefix = prefix, label = label)
        if experiment_id is not None and self._find_child(root_id, exp_id) is not None:
            raise FileExistsError(
                f"Experiment folder '{exp_id}' already exists in Google Drive '{self.root_folder_name}'. "
                "Refusing to overwrite existing experiment outputs."
            )
        exp_folder_id = self.ensure_subfolder(root_id, exp_id)
        ckpts_id = self.ensure_subfolder(exp_folder_id, "checkpoints")
        logs_id = self.ensure_subfolder(exp_folder_id, "logs")
        evals_id = self.ensure_subfolder(exp_folder_id, "evals")
        return DriveExperimentLayout(
            experiment_id = exp_id,
            root_folder_id = root_id,
            experiment_folder_id = exp_folder_id,
            checkpoints_folder_id = ckpts_id,
            logs_folder_id = logs_id,
            evals_folder_id = evals_id,
        )

    def open_experiment(self, experiment_id: str) -> DriveExperimentLayout:
        """Attach to an existing versioned experiment directory tree for resume/sync."""
        root_id = self.resolve_root_folder()
        exp_item = self._find_child(root_id, experiment_id)
        if exp_item is None:
            raise FileNotFoundError(
                f"Experiment folder '{experiment_id}' not found in Drive '{self.root_folder_name}'."
            )
        exp_id_str = str(exp_item["id"])
        return DriveExperimentLayout(
            experiment_id = experiment_id,
            root_folder_id = root_id,
            experiment_folder_id = exp_id_str,
            checkpoints_folder_id = self.ensure_subfolder(exp_id_str, "checkpoints"),
            logs_folder_id = self.ensure_subfolder(exp_id_str, "logs"),
            evals_folder_id = self.ensure_subfolder(exp_id_str, "evals"),
        )

    def upload_file_verified(
        self,
        local_path: Path,
        *,
        parent_id: str,
        allow_update_existing: bool = False,
    ) -> dict[str, Any]:
        """Upload *local_path* into *parent_id* and verify remote size and MD5 integrity."""
        path = Path(local_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Cannot upload non-existent file: {path}")

        hashes = compute_file_hashes(path)
        existing = self._find_child(parent_id, path.name)
        if existing is not None:
            if not allow_update_existing:
                # Never overwrite immutable checkpoints; verify existing upload matches local file.
                info = self.get_file_info(str(existing["id"]))
                remote_size = int(info.get("size", -1) or -1)
                remote_md5 = str(info.get("md5Checksum", "") or "")
                if remote_size == hashes["size_bytes"] and (not remote_md5 or remote_md5 == hashes["md5"]):
                    return {
                        "file_id": str(existing["id"]),
                        "name": path.name,
                        "action": "already_verified",
                        **hashes,
                    }
                raise FileExistsError(
                    f"Immutable file '{path.name}' already exists in Drive folder {parent_id} with different content."
                )
            res = self._run_gdrive(["mutate", "update", str(existing["id"]), str(path)])
            file_id = str(existing["id"])
            action = "updated"
        else:
            res = self._run_gdrive(["mutate", "upload", str(path), "--parent", parent_id])
            items = self._extract_items(res)
            if not items or "id" not in items[0]:
                raise RuntimeError(f"Unexpected upload response for {path.name}: {res}")
            file_id = str(items[0]["id"])
            self._folder_cache.setdefault(parent_id, {})[path.name] = {"id": file_id, "name": path.name}
            action = "uploaded"

        info = self.get_file_info(file_id)
        remote_size = int(info.get("size", -1) or -1)
        if remote_size != hashes["size_bytes"]:
            raise RuntimeError(
                f"Drive upload size mismatch for {path.name}: local={hashes['size_bytes']} remote={remote_size}"
            )
        remote_md5 = str(info.get("md5Checksum", "") or "")
        if remote_md5 and remote_md5.lower() != hashes["md5"].lower():
            raise RuntimeError(
                f"Drive upload MD5 mismatch for {path.name}: local={hashes['md5']} remote={remote_md5}"
            )
        return {
            "file_id": file_id,
            "name": path.name,
            "action": action,
            "remote_md5": remote_md5 or None,
            **hashes,
        }

    def get_file_info(self, file_id: str) -> dict[str, Any]:
        res = self._run_gdrive(["readonly", "info", file_id])
        items = self._extract_items(res)
        return items[0] if items else dict(res) if isinstance(res, dict) else {}

    def trash_file(
        self,
        file_id: str,
        *,
        parent_id: str | None = None,
        name: str | None = None,
    ) -> Any:
        """Move a single Drive file into Trash (reversible; never empties trash)."""
        res = self._run_gdrive(["mutate", "trash", str(file_id)])
        if parent_id is not None and name is not None and parent_id in self._folder_cache:
            self._folder_cache[parent_id].pop(name, None)
        return res

    def prune_experiment_checkpoints(
        self,
        manifest: dict[str, Any],
        *,
        max_to_keep: int,
        checkpoints_folder_id: str,
    ) -> list[str]:
        """Keep only the newest *max_to_keep* ``ckpt_<N>.pt`` files in this experiment's Drive folder.

        Only trashes checkpoints explicitly tracked in ``manifest["checkpoints"]`` for the current
        experiment; never touches other folders, logs, evals, or historical experiments.
        """
        limit = int(max_to_keep)
        if limit <= 0:
            return []
        uploaded: dict[str, Any] = manifest.setdefault("checkpoints", {})
        numbered: list[tuple[int, str]] = []
        for fname in list(uploaded.keys()):
            m = _CKPT_STEP_RE.match(fname)
            if m is not None:
                numbered.append((int(m.group(1)), fname))
        if len(numbered) <= limit:
            return []

        numbered.sort(key = lambda item: item[0], reverse = True)
        to_prune = numbered[limit:]
        pruned_records: dict[str, Any] = manifest.setdefault("pruned_checkpoints", {})
        pruned_names: list[str] = []
        for _, fname in to_prune:
            rec = uploaded.get(fname)
            file_id = str(rec.get("file_id", "")) if isinstance(rec, dict) else ""
            if file_id:
                self.trash_file(file_id, parent_id = checkpoints_folder_id, name = fname)
            uploaded.pop(fname, None)
            if isinstance(rec, dict):
                pruned_records[fname] = {**rec, "action": "trashed_by_retention"}
            else:
                pruned_records[fname] = {"name": fname, "action": "trashed_by_retention"}
            pruned_names.append(fname)
        return pruned_names

    def download_file_verified(
        self,
        file_id: str,
        *,
        out_path: Path,
        expected_sha256: str | None = None,
        expected_size: int | None = None,
    ) -> dict[str, Any]:
        """Download *file_id* to *out_path* and verify size/checksum."""
        dst = Path(out_path).resolve()
        dst.parent.mkdir(parents = True, exist_ok = True)
        tmp = dst.with_suffix(dst.suffix + ".dl")
        if tmp.exists():
            tmp.unlink()
        self._run_gdrive(["readonly", "download", file_id, "--out", str(tmp)], expect_json = False)
        hashes = compute_file_hashes(tmp)
        if expected_size is not None and hashes["size_bytes"] != int(expected_size):
            tmp.unlink(missing_ok = True)
            raise RuntimeError(
                f"Downloaded size mismatch for {file_id}: got {hashes['size_bytes']}, expected {expected_size}"
            )
        if expected_sha256 is not None and hashes["sha256"].lower() != expected_sha256.lower():
            tmp.unlink(missing_ok = True)
            raise RuntimeError(
                f"Downloaded SHA-256 mismatch for {file_id}: got {hashes['sha256']}, expected {expected_sha256}"
            )
        tmp.replace(dst)
        return {"path": str(dst), "file_id": file_id, **hashes}


__all__ = [
    "DriveExperimentLayout",
    "GDriveExperimentStore",
    "GracefulStopGuard",
    "compute_file_hashes",
    "find_latest_local_checkpoint",
    "write_latest_checkpoint_pointer",
]
