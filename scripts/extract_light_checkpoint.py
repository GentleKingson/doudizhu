#!/usr/bin/env python3
"""Stream-extract a lightweight portable MARVEL checkpoint from a huge `ddz-full-checkpoint-v1` `.pt.gz` or `.pt`.

Reads only `data.pkl` and the model/optimizer tensor storages from the front of the archive
(typically ~65 MiB instead of decompressing a 35+ GB replay/sampler snapshot), validates
CRC32 checksums on every extracted tensor blob, checks 0 NaN/Inf, verifies `strict=True`
loading into `Agent` and `CentralCritic` + optimizer step compatibility, and writes an
atomic CPU-portable `.pt` checkpoint.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import struct
from typing import Any, BinaryIO, Mapping
import zlib

import torch

from marvel.config import TrainConfig, deserialize_train_config
from marvel.model import Agent, CentralCritic
from marvel.model.base import BaseMarvelModule
from marvel.model.checkpointable import save_checkpoint_payload_file
from marvel.runtime.checkpoints import CheckpointState, load_checkpoint_into_state
from marvel.runtime.persistence import compute_file_hashes

DEFAULT_KEEP_KEYS: tuple[str, ...] = (
    "agent_resume_state_dict",
    "critic_state_dict",
    "agent_state_dict",
    "agent_optimizer_state_dict",
    "critic_optimizer_state_dict",
    "iteration",
    "total_env_steps",
    "total_game_steps",
    "train_config",
)

_STORAGE_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "FloatStorage": (torch.float32, 4),
    "DoubleStorage": (torch.float64, 8),
    "HalfStorage": (torch.float16, 2),
    "BFloat16Storage": (torch.bfloat16, 2),
    "LongStorage": (torch.int64, 8),
    "IntStorage": (torch.int32, 4),
    "ShortStorage": (torch.int16, 2),
    "CharStorage": (torch.int8, 1),
    "ByteStorage": (torch.uint8, 1),
    "BoolStorage": (torch.bool, 1),
}

_ZIP_LOCAL_SIG = b"PK\x03\x04"
_ZIP_DD_SIG = b"PK\x07\x08"
_ZIP_CD_SIG = b"PK\x01\x02"


class _StorageRef:
    __slots__ = ("stype_name", "key", "location", "numel")

    def __init__(self, stype_name: str, key: str, location: str, numel: int) -> None:
        self.stype_name = str(stype_name)
        self.key = str(key)
        self.location = str(location)
        self.numel = int(numel)


class _TensorRef:
    __slots__ = ("storage", "offset", "size", "stride", "requires_grad")

    def __init__(
        self,
        storage: _StorageRef,
        offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
        requires_grad: bool,
    ) -> None:
        self.storage = storage
        self.offset = int(offset)
        self.size = tuple(int(s) for s in size)
        self.stride = tuple(int(s) for s in stride)
        self.requires_grad = bool(requires_grad)


class _MetadataUnpickler(pickle.Unpickler):
    def __init__(self, file_obj: BinaryIO, storage_specs: dict[str, tuple[str, int]]) -> None:
        super().__init__(file_obj)
        self._storage_specs = storage_specs

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, req_grad, _hooks, _meta = None: _TensorRef(
                storage, offset, size, stride, req_grad
            )
        if module == "torch._utils" and name == "_rebuild_from_type_v2":
            return lambda func, _new_type, args, _state: func(*args)
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module in ("torch", "torch._C"):
            if name == "Size":
                return tuple
            return getattr(torch, name)
        return super().find_class(module, name)

    def persistent_load(self, saved_id: Any) -> _StorageRef:
        _tag, stype, key, location, numel = saved_id
        stype_name = stype.__name__ if hasattr(stype, "__name__") else str(stype)
        key_str = str(key)
        self._storage_specs[key_str] = (stype_name, int(numel))
        return _StorageRef(stype_name, key_str, str(location), int(numel))


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF after reading {len(buf)}/{n} bytes.")
        buf.extend(chunk)
    return bytes(buf)


def _skip_exact(stream: BinaryIO, n: int, *, chunk_size: int = 4 * 1024 * 1024) -> None:
    remaining = int(n)
    while remaining > 0:
        to_read = min(remaining, chunk_size)
        chunk = stream.read(to_read)
        if not chunk:
            raise EOFError(f"Unexpected EOF while skipping ({remaining} bytes left).")
        remaining -= len(chunk)


def _parse_zip64_sizes(extra: bytes, csize: int, usize: int) -> tuple[int, int]:
    real_csize, real_usize = csize, usize
    pos = 0
    while pos + 4 <= len(extra):
        eid, esz = struct.unpack_from("<HH", extra, pos)
        if eid == 0x0001:
            epos = pos + 4
            if usize == 0xFFFFFFFF and epos + 8 <= pos + 4 + esz:
                real_usize = struct.unpack_from("<Q", extra, epos)[0]
                epos += 8
            if csize == 0xFFFFFFFF and epos + 8 <= pos + 4 + esz:
                real_csize = struct.unpack_from("<Q", extra, epos)[0]
        pos += 4 + esz
    return real_csize, real_usize


def _consume_data_descriptor_and_peek_sig(
    stream: BinaryIO,
    *,
    expected_crc: int | None = None,
    entry_name: str = "",
) -> bytes:
    dd_sig = _read_exact(stream, 4)
    if dd_sig != _ZIP_DD_SIG:
        raise RuntimeError(f"Expected ZIP data descriptor after {entry_name!r}, got {dd_sig!r}.")
    crc32_val = struct.unpack("<I", _read_exact(stream, 4))[0]
    if expected_crc is not None and (crc32_val & 0xFFFFFFFF) != (expected_crc & 0xFFFFFFFF):
        raise ValueError(
            f"CRC32 mismatch on {entry_name!r}: descriptor=0x{crc32_val:08x}, computed=0x{expected_crc:08x}."
        )
    _read_exact(stream, 8)  # 32-bit csize + usize (or lower 64-bit csize)
    nxt = _read_exact(stream, 4)
    if nxt in (_ZIP_LOCAL_SIG, _ZIP_CD_SIG):
        return nxt
    # ZIP64 data descriptor has 8-byte csize + 8-byte usize (8 extra bytes total).
    _read_exact(stream, 4)
    nxt2 = _read_exact(stream, 4)
    if nxt2 not in (_ZIP_LOCAL_SIG, _ZIP_CD_SIG):
        raise RuntimeError(f"Unexpected ZIP signature after ZIP64 descriptor for {entry_name!r}: {nxt2!r}.")
    return nxt2


def _collect_storage_keys(obj: Any, out: set[str]) -> None:
    if isinstance(obj, _TensorRef):
        out.add(obj.storage.key)
    elif isinstance(obj, _StorageRef):
        out.add(obj.key)
    elif isinstance(obj, Mapping):
        for val in obj.values():
            _collect_storage_keys(val, out)
    elif isinstance(obj, (list, tuple)):
        for val in obj:
            _collect_storage_keys(val, out)


def _materialize_cpu_payload(
    obj: Any,
    *,
    raw_blobs: Mapping[str, bytes],
    storage_specs: Mapping[str, tuple[str, int]],
    tensor_cache: dict[str, torch.Tensor],
) -> Any:
    if isinstance(obj, _TensorRef):
        key = obj.storage.key
        stype_name, _numel = storage_specs[key]
        dtype, _elem_bytes = _STORAGE_DTYPE_MAP[stype_name]
        if key not in tensor_cache:
            buf = bytearray(raw_blobs[key])
            tensor_cache[key] = torch.frombuffer(buf, dtype = dtype).clone()
        base = tensor_cache[key]
        return torch.as_strided(base, obj.size, obj.stride, obj.offset).clone()
    if isinstance(obj, OrderedDict):
        return OrderedDict(
            (k, _materialize_cpu_payload(v, raw_blobs = raw_blobs, storage_specs = storage_specs, tensor_cache = tensor_cache))
            for k, v in obj.items()
        )
    if isinstance(obj, dict):
        return {
            k: _materialize_cpu_payload(v, raw_blobs = raw_blobs, storage_specs = storage_specs, tensor_cache = tensor_cache)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [
            _materialize_cpu_payload(v, raw_blobs = raw_blobs, storage_specs = storage_specs, tensor_cache = tensor_cache)
            for v in obj
        ]
    if isinstance(obj, tuple):
        return tuple(
            _materialize_cpu_payload(v, raw_blobs = raw_blobs, storage_specs = storage_specs, tensor_cache = tensor_cache)
            for v in obj
        )
    return obj


def _count_nonfinite(obj: Any) -> tuple[int, int, int]:
    tensors = 0
    nans = 0
    infs = 0

    def _walk(x: Any) -> None:
        nonlocal tensors, nans, infs
        if isinstance(x, torch.Tensor):
            tensors += 1
            if x.is_floating_point():
                nans += int(torch.isnan(x).sum().item())
                infs += int(torch.isinf(x).sum().item())
        elif isinstance(x, Mapping):
            for v in x.values():
                _walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                _walk(v)

    _walk(obj)
    return tensors, nans, infs


def _open_archive_stream(source_path: Path) -> BinaryIO:
    with source_path.open("rb") as fh:
        magic2 = fh.read(2)
    if magic2 == b"\x1f\x8b":
        return gzip.open(source_path, "rb")  # type: ignore[return-value]
    return source_path.open("rb")


def extract_light_checkpoint(
    source_path: str | Path,
    output_path: str | Path,
    *,
    keep_keys: tuple[str, ...] = DEFAULT_KEEP_KEYS,
    expected_source_sha256: str | None = None,
    verify_load_and_step: bool = True,
) -> dict[str, Any]:
    """Stream-extract a lightweight MARVEL checkpoint and verify full model/optimizer integrity."""
    src = Path(source_path).resolve()
    dst = Path(output_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source checkpoint archive not found: {src}")

    source_sha256: str | None = None
    if expected_source_sha256 is not None:
        hashes = compute_file_hashes(src)
        source_sha256 = str(hashes["sha256"])
        if source_sha256.lower() != expected_source_sha256.strip().lower():
            raise ValueError(
                f"Source SHA-256 mismatch for {src}: expected {expected_source_sha256}, got {source_sha256}."
            )

    storage_specs: dict[str, tuple[str, int]] = {}
    raw_blobs: dict[str, bytes] = {}
    needed_keys: set[str] = set()
    parsed_root: Any = None
    byteorder_seen: str | None = None

    with _open_archive_stream(src) as stream:
        sig = _read_exact(stream, 4)
        if sig != _ZIP_LOCAL_SIG:
            raise ValueError(f"Expected PyTorch ZIP checkpoint inside {src}, got magic {sig!r}.")

        while sig == _ZIP_LOCAL_SIG:
            hdr = _read_exact(stream, 26)
            _ver, flags, comp, _mtime, _mdate, crc, csize, usize, nlen, elen = struct.unpack("<HHHHHIIIHH", hdr)
            name = _read_exact(stream, nlen).decode("utf-8", errors = "replace")
            extra = _read_exact(stream, elen)
            real_csize, _real_usize = _parse_zip64_sizes(extra, csize, usize)

            if comp != 0:
                raise RuntimeError(
                    f"Unsupported ZIP compression method {comp} for entry {name!r}; expected STORED (0)."
                )

            if name.endswith("/data.pkl") or name == "data.pkl":
                if flags & 0x08:
                    parsed_root = _MetadataUnpickler(stream, storage_specs).load()
                    sig = _consume_data_descriptor_and_peek_sig(stream, entry_name = name)
                else:
                    pkl_bytes = _read_exact(stream, real_csize)
                    actual_crc = zlib.crc32(pkl_bytes) & 0xFFFFFFFF
                    if actual_crc != (crc & 0xFFFFFFFF):
                        raise ValueError(f"CRC32 mismatch on {name!r}.")
                    import io
                    parsed_root = _MetadataUnpickler(io.BytesIO(pkl_bytes), storage_specs).load()
                    sig = _read_exact(stream, 4)

                if not isinstance(parsed_root, Mapping):
                    raise TypeError(f"Expected checkpoint payload mapping, got {type(parsed_root)}.")
                for k in keep_keys:
                    if k in parsed_root:
                        _collect_storage_keys(parsed_root[k], needed_keys)
                if not needed_keys:
                    raise RuntimeError(
                        f"No tensor storages found for requested keys {keep_keys}. "
                        f"Available keys: {list(parsed_root.keys())}."
                    )
                continue

            if "/data/" in name:
                key_str = name.rsplit("/", 1)[-1]
                if key_str not in storage_specs:
                    raise KeyError(f"Storage key {key_str!r} in ZIP was not referenced by data.pkl.")
                stype_name, numel = storage_specs[key_str]
                if stype_name not in _STORAGE_DTYPE_MAP:
                    raise TypeError(f"Unsupported storage type {stype_name!r} for key {key_str!r}.")
                _dtype, elem_bytes = _STORAGE_DTYPE_MAP[stype_name]
                nbytes = numel * elem_bytes

                if key_str in needed_keys:
                    blob = _read_exact(stream, nbytes)
                    actual_crc = zlib.crc32(blob) & 0xFFFFFFFF
                    raw_blobs[key_str] = blob
                    if flags & 0x08:
                        sig = _consume_data_descriptor_and_peek_sig(
                            stream, expected_crc = actual_crc, entry_name = name
                        )
                    else:
                        if actual_crc != (crc & 0xFFFFFFFF):
                            raise ValueError(f"CRC32 mismatch on {name!r}.")
                        sig = _read_exact(stream, 4)
                    if len(raw_blobs) == len(needed_keys):
                        break
                else:
                    _skip_exact(stream, nbytes)
                    if flags & 0x08:
                        sig = _consume_data_descriptor_and_peek_sig(stream, entry_name = name)
                    else:
                        sig = _read_exact(stream, 4)
                continue

            # Small metadata entry (e.g., byteorder / version)
            if flags & 0x08:
                meta_buf = bytearray()
                while True:
                    b = _read_exact(stream, 1)
                    meta_buf.extend(b)
                    if len(meta_buf) >= 4 and meta_buf[-4:] == _ZIP_DD_SIG:
                        content = bytes(meta_buf[:-4])
                        break
                if name.endswith("/byteorder") or name == "byteorder":
                    byteorder_seen = content.decode("ascii", errors = "replace").strip()
                crc32_val = struct.unpack("<I", _read_exact(stream, 4))[0]
                if (zlib.crc32(content) & 0xFFFFFFFF) != (crc32_val & 0xFFFFFFFF):
                    raise ValueError(f"CRC32 mismatch on metadata entry {name!r}.")
                _read_exact(stream, 8)
                nxt = _read_exact(stream, 4)
                if nxt not in (_ZIP_LOCAL_SIG, _ZIP_CD_SIG):
                    _read_exact(stream, 4)
                    nxt = _read_exact(stream, 4)
                sig = nxt
            else:
                content = _read_exact(stream, real_csize)
                if name.endswith("/byteorder") or name == "byteorder":
                    byteorder_seen = content.decode("ascii", errors = "replace").strip()
                sig = _read_exact(stream, 4)

    if byteorder_seen is not None and byteorder_seen != "little":
        raise RuntimeError(f"Unsupported checkpoint byteorder: {byteorder_seen!r} (expected 'little').")
    if parsed_root is None:
        raise RuntimeError(f"Did not find data.pkl inside {src}.")
    missing_blobs = needed_keys - set(raw_blobs.keys())
    if missing_blobs:
        raise RuntimeError(f"Missing {len(missing_blobs)} required storage blobs: {sorted(missing_blobs)[:10]}")

    tensor_cache: dict[str, torch.Tensor] = {}
    light_payload: dict[str, Any] = {}
    dropped_keys = [k for k in parsed_root.keys() if k not in keep_keys]
    for key in keep_keys:
        if key in parsed_root:
            light_payload[key] = _materialize_cpu_payload(
                parsed_root[key],
                raw_blobs = raw_blobs,
                storage_specs = storage_specs,
                tensor_cache = tensor_cache,
            )

    tensor_count, nan_count, inf_count = _count_nonfinite(light_payload)
    if nan_count > 0 or inf_count > 0:
        raise ValueError(f"Extracted checkpoint contains non-finite values: NaN={nan_count}, Inf={inf_count}.")

    saved_path = save_checkpoint_payload_file(light_payload, dst)
    out_hashes = compute_file_hashes(saved_path)

    verification: dict[str, Any] = {"verified": False}
    if verify_load_and_step:
        reloaded = torch.load(str(saved_path), map_location = torch.device("cpu"))
        inferred_cfg = deserialize_train_config(reloaded.get("train_config")) or TrainConfig(
            game_name = "doudizhu", device = "cpu"
        )
        inferred_cfg.device = "cpu"
        inferred_cfg.use_compile = False
        BaseMarvelModule.resolve_checkpoint_config(reloaded, cfg = inferred_cfg)

        has_critic = "critic_state_dict" in reloaded
        agent_base = Agent(inferred_cfg, enable_value_head = (not has_critic))
        agent_merged = Agent(inferred_cfg, enable_value_head = (not has_critic))
        if "agent_resume_state_dict" in reloaded:
            agent_base.load_state_dict(reloaded["agent_resume_state_dict"], strict = True)
        if "agent_state_dict" in reloaded:
            agent_merged.load_state_dict(reloaded["agent_state_dict"], strict = True)

        entries: dict[str, Any] = {
            "agent_resume_state_dict": agent_base,
            "agent_state_dict": agent_merged,
            "iteration": 0,
            "total_env_steps": 0,
            "total_game_steps": 0,
        }
        agent_opt = agent_base.configure_optimizer(lr = 4e-4, optimizer = inferred_cfg.optimizer)
        if "agent_optimizer_state_dict" in reloaded:
            entries["agent_optimizer_state_dict"] = agent_opt

        critic_opt = None
        if has_critic:
            critic_base = CentralCritic(inferred_cfg, output_mode = "qvalue")
            critic_base.load_state_dict(reloaded["critic_state_dict"], strict = True)
            entries["critic_state_dict"] = critic_base
            critic_opt = critic_base.configure_optimizer(lr = 4e-4, optimizer = inferred_cfg.optimizer)
            if "critic_optimizer_state_dict" in reloaded:
                entries["critic_optimizer_state_dict"] = critic_opt

        state = CheckpointState(entries)
        load_checkpoint_into_state(reloaded, state)

        # Verify loaded optimizers execute cleanly on CPU.
        for p in agent_base.parameters():
            p.grad = torch.zeros_like(p)
        agent_opt.step()
        if critic_opt is not None:
            for p in entries["critic_state_dict"].parameters():
                p.grad = torch.zeros_like(p)
            critic_opt.step()

        verification = {
            "verified": True,
            "strict_model_load": True,
            "optimizer_step_ok": True,
            "iteration": int(state.iteration),
            "total_env_steps": int(state.get("total_env_steps", 0) or 0),
            "total_game_steps": int(state.get("total_game_steps", 0) or 0),
            "model_architecture": inferred_cfg.model.architecture,
        }

    return {
        "source_path": str(src),
        "source_sha256": source_sha256,
        "output_path": str(saved_path),
        "output_size_bytes": int(out_hashes["size_bytes"]),
        "output_sha256": str(out_hashes["sha256"]),
        "output_md5": str(out_hashes["md5"]),
        "kept_keys": [k for k in keep_keys if k in light_payload],
        "dropped_keys": dropped_keys,
        "extracted_storages": len(raw_blobs),
        "tensor_count": tensor_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "verification": verification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description = "Stream-extract a lightweight portable MARVEL checkpoint from a .pt.gz or .pt archive."
    )
    parser.add_argument("source", type = Path, help = "Path to source .pt.gz or .pt checkpoint archive.")
    parser.add_argument("output", type = Path, help = "Destination path for extracted lightweight .pt file.")
    parser.add_argument(
        "--meta-json",
        type = Path,
        default = None,
        help = "Optional companion ddz-full-checkpoint-v1 .json file for source SHA-256 verification.",
    )
    parser.add_argument("--expected-sha256", type = str, default = None, help = "Expected source SHA-256 hex digest.")
    parser.add_argument("--report-json", type = Path, default = None, help = "Optional output path for JSON summary.")
    parser.add_argument("--skip-verify", action = "store_true", help = "Skip strict model/optimizer reload verification.")
    args = parser.parse_args()

    expected_sha = args.expected_sha256
    if expected_sha is None and args.meta_json is not None:
        meta = json.loads(args.meta_json.read_text(encoding = "utf-8"))
        expected_sha = meta.get("sha256")

    summary = extract_light_checkpoint(
        args.source,
        args.output,
        expected_source_sha256 = expected_sha,
        verify_load_and_step = not args.skip_verify,
    )
    print(json.dumps(summary, indent = 2, ensure_ascii = False))
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents = True, exist_ok = True)
        args.report_json.write_text(json.dumps(summary, indent = 2, ensure_ascii = False) + "\n", encoding = "utf-8")


if __name__ == "__main__":
    main()
