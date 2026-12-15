#!/usr/bin/env python3
"""Strict validator for DouDiZhu 7-tier (L0-L6) ``tiers_manifest.json`` v2."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from marvel.policy_controls import PolicyControlConfig, SUPPORTED_PERSONAS


REQUIRED_TIERS = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")
VALID_MODES = frozenset({"pure_policy", "kagami_endgame_exact", "kagami_hybrid"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_artifact_path(entry: dict[str, Any], base_dir: Path | None) -> Path | None:
    rel = entry.get("relative_path")
    if base_dir is not None and rel:
        cand = base_dir / str(rel)
        if cand.exists():
            return cand
    lp = entry.get("local_path")
    if lp:
        return Path(str(lp))
    if base_dir is not None and rel:
        return base_dir / str(rel)
    return None


def _validate_artifact(
    tid: str,
    role: str,
    art: Any,
    *,
    base_dir: Path | None,
    check_files: bool,
    check_sha256: bool,
    errors: list[str],
) -> None:
    if not isinstance(art, dict):
        errors.append(f"[{tid}] artifact '{role}' must be an object.")
        return
    for key in ("filename", "size_bytes", "sha256"):
        if key not in art:
            errors.append(f"[{tid}] artifact '{role}' missing required key '{key}'.")
    if not check_files:
        return
    path = _resolve_artifact_path(art, base_dir)
    if path is None or not path.exists():
        errors.append(f"[{tid}] artifact '{role}' file not found: {path}")
        return
    actual_size = path.stat().st_size
    exp_size = art.get("size_bytes")
    if exp_size is not None and int(actual_size) != int(exp_size):
        errors.append(f"[{tid}] artifact '{role}' size mismatch: actual={actual_size} expected={exp_size}")
    if check_sha256 and art.get("sha256"):
        actual_sha = _sha256_file(path)
        if actual_sha != str(art["sha256"]):
            errors.append(
                f"[{tid}] artifact '{role}' sha256 mismatch: actual={actual_sha} expected={art['sha256']}"
            )


def validate_manifest_dict(
    manifest: dict[str, Any],
    *,
    base_dir: Path | None = None,
    check_files: bool = True,
    check_sha256: bool = True,
) -> list[str]:
    """Validate an in-memory tiers_manifest v2 dict; returns a list of error strings."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["Manifest root must be a JSON object."]

    schema_ver = str(manifest.get("schema_version", ""))
    if not schema_ver.startswith("2."):
        errors.append(f"Expected schema_version '2.x'; got {schema_ver!r}.")

    tiers = manifest.get("tiers")
    if not isinstance(tiers, dict):
        errors.append("Missing or invalid 'tiers' dict.")
        return errors

    for tid in REQUIRED_TIERS:
        if tid not in tiers:
            errors.append(f"Missing required tier '{tid}'.")
            continue
        spec = tiers[tid]
        if not isinstance(spec, dict):
            errors.append(f"[{tid}] tier entry must be an object.")
            continue
        mode = spec.get("mode")
        if mode not in VALID_MODES:
            errors.append(f"[{tid}] invalid mode {mode!r}; expected one of {sorted(VALID_MODES)}.")

        inf = spec.get("inference")
        if not isinstance(inf, dict):
            errors.append(f"[{tid}] missing or invalid 'inference' dict.")
        else:
            pc_raw = inf.get("policy_controls")
            if not isinstance(pc_raw, dict):
                errors.append(f"[{tid}] inference.policy_controls must be an object.")
            else:
                try:
                    pc = PolicyControlConfig.from_dict(pc_raw)
                except Exception as exc:
                    errors.append(f"[{tid}] invalid inference.policy_controls: {exc}")
                else:
                    if not pc.force_one_move_win:
                        errors.append(f"[{tid}] inference.policy_controls.force_one_move_win must be true.")

        if mode == "pure_policy":
            _validate_artifact(
                tid,
                "policy",
                spec.get("artifact"),
                base_dir = base_dir,
                check_files = check_files,
                check_sha256 = check_sha256,
                errors = errors,
            )
        else:
            arts = spec.get("artifacts")
            if not isinstance(arts, dict):
                errors.append(f"[{tid}] search tier must provide 'artifacts' dict with 'policy' and 'belief'.")
            else:
                for role in ("policy", "belief"):
                    _validate_artifact(
                        tid,
                        role,
                        arts.get(role),
                        base_dir = base_dir,
                        check_files = check_files,
                        check_sha256 = check_sha256,
                        errors = errors,
                    )

    # Validate P2 personas
    personas = manifest.get("personas")
    if not isinstance(personas, dict):
        errors.append("Missing or invalid top-level 'personas' dict.")
    else:
        for name in sorted(SUPPORTED_PERSONAS):
            if name not in personas:
                errors.append(f"personas missing required preset '{name}'.")

    # Validate P2 table_pairing_rules
    pairing = manifest.get("table_pairing_rules")
    if not isinstance(pairing, dict):
        errors.append("Missing or invalid top-level 'table_pairing_rules' dict.")
    else:
        mapping = pairing.get("human_peasant_teammate_tier")
        if not isinstance(mapping, dict):
            errors.append("table_pairing_rules missing 'human_peasant_teammate_tier' mapping.")
        else:
            valid_tier_set = set(REQUIRED_TIERS)
            for tid in REQUIRED_TIERS:
                if tid not in mapping:
                    errors.append(f"table_pairing_rules.human_peasant_teammate_tier missing key '{tid}'.")
                elif str(mapping[tid]) not in valid_tier_set:
                    errors.append(
                        f"table_pairing_rules.human_peasant_teammate_tier['{tid}'] points to unknown tier '{mapping[tid]}'."
                    )

    # Validate P2 dda_rules
    dda = manifest.get("dda_rules")
    if not isinstance(dda, dict):
        errors.append("Missing or invalid top-level 'dda_rules' dict.")
    else:
        band = dda.get("target_player_wp_band")
        if not (isinstance(band, list) and len(band) == 2 and 0.0 < float(band[0]) < float(band[1]) < 1.0):
            errors.append(f"dda_rules.target_player_wp_band must be [low, high] in (0, 1); got {band!r}.")
        for key in ("min_tier", "max_tier"):
            if str(dda.get(key, "")) not in set(REQUIRED_TIERS):
                errors.append(f"dda_rules.{key} must be one of {REQUIRED_TIERS}; got {dda.get(key)!r}.")

    return errors


def validate_manifest_file(
    manifest_path: str | Path,
    *,
    check_files: bool = True,
    check_sha256: bool = True,
) -> list[str]:
    path = Path(manifest_path)
    if not path.exists():
        return [f"Manifest file does not exist: {path}"]
    data = json.loads(path.read_text(encoding = "utf-8"))
    return validate_manifest_dict(
        data,
        base_dir = path.parent,
        check_files = check_files,
        check_sha256 = check_sha256,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = "Validate tiers_manifest.json v2 (L0-L6 + P0/P2).")
    parser.add_argument("manifest", type = Path, help = "Path to tiers_manifest.json")
    parser.add_argument("--no-check-files", action = "store_true", help = "Skip checking artifact file existence/size")
    parser.add_argument("--no-check-sha256", action = "store_true", help = "Skip computing artifact SHA-256 hashes")
    args = parser.parse_args(argv)

    errors = validate_manifest_file(
        args.manifest,
        check_files = not args.no_check_files,
        check_sha256 = not args.no_check_sha256,
    )
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file = sys.stderr)
        return 1
    print(f"OK: {args.manifest} passed tiers_manifest v2 validation (7 tiers + P0/P2 schema).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
