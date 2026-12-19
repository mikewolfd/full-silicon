"""Shared HuggingFace snapshot resolution and tokenizer asset copying."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Sequence

DEFAULT_SHA256_MANIFEST_FILENAME: str = "sha256_manifest.json"

DEFAULT_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
)


def is_hf_offline(local_files_only: bool = False) -> bool:
    """Return True when offline mode is requested explicitly or via `HF_HUB_OFFLINE`."""
    return bool(local_files_only) or (
        os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    )


def resolve_hf_model_dir(
    model_dir: str | Path | None,
    repo_id: str,
    *,
    local_files_only: bool = False,
) -> Path:
    if model_dir is not None:
        return Path(model_dir).expanduser().resolve()
    from huggingface_hub import snapshot_download

    eff_offline = is_hf_offline(local_files_only)
    return Path(snapshot_download(repo_id=repo_id, local_files_only=eff_offline))


def _snapshot_has_payload(
    snap_dir: Path,
    subdirs: Sequence[str] | None = None,
) -> bool:
    """Return True when `snap_dir` contains non-metadata payload files (not just README/.gitattributes)."""
    if not snap_dir.is_dir():
        return False
    skip_names = {"README.md", ".gitattributes"}
    if subdirs is not None:
        if not subdirs:
            return False
        for sub in subdirs:
            sub_path = snap_dir / sub
            if sub_path.is_file():
                continue
            if not sub_path.is_dir():
                return False
            has_file = any(
                bool(filenames)
                for _cur, _dirnames, filenames in os.walk(sub_path, followlinks=True)
            )
            if not has_file:
                return False
        return True
    return any(p.name not in skip_names for p in snap_dir.iterdir())


def _resolve_cached_or_download(
    repo_id: str,
    *,
    local_files_only: bool = False,
    downloader: Callable[..., str | Path] | None = None,
    validator: Callable[[Path], bool] | None = None,
) -> Path:
    eff_offline = is_hf_offline(local_files_only)
    if downloader is not None:
        if eff_offline:
            return Path(downloader(repo_id=repo_id, local_files_only=True))
        try:
            cand = Path(downloader(repo_id=repo_id, local_files_only=True))
            if validator is None or validator(cand):
                return cand
        except Exception:
            pass
        return Path(downloader(repo_id=repo_id, local_files_only=False))
    if eff_offline:
        return resolve_hf_model_dir(None, repo_id, local_files_only=True)
    try:
        cand = resolve_hf_model_dir(None, repo_id, local_files_only=True)
        if validator is None or validator(cand):
            return cand
    except Exception:
        pass
    return resolve_hf_model_dir(None, repo_id, local_files_only=False)


def materialize_hf_snapshot(
    repo_id: str,
    dst_dir: Path | str,
    *,
    subdirs: Sequence[str] | None = None,
    local_files_only: bool = False,
    overwrite: bool = False,
    downloader: Callable[..., str | Path] | None = None,
    validator: Callable[[Path], bool] | None = None,
) -> Path:
    """Materialize a Hugging Face snapshot into `dst_dir` with symlink-free hardlinks/copies.

    Skips repository metadata files (`README.md`, `.gitattributes`) and optionally limits
    materialization to specific top-level `subdirs` that exist in the snapshot.
    """
    eff_validator = validator if validator is not None else (lambda p: _snapshot_has_payload(p, subdirs))
    snap_dir = _resolve_cached_or_download(
        repo_id,
        local_files_only=local_files_only,
        downloader=downloader,
        validator=eff_validator,
    ).resolve()
    dst_root = Path(dst_dir).expanduser().resolve()
    dst_root.mkdir(parents=True, exist_ok=True)

    skip_names = {"README.md", ".gitattributes"}
    if subdirs is None:
        roots: list[tuple[Path, Path]] = [(snap_dir, dst_root)]
    else:
        roots = [
            (snap_dir / sub, dst_root / sub)
            for sub in subdirs
            if (snap_dir / sub).exists()
        ]

    for src_base, dst_base in roots:
        for cur_dir, _dirnames, filenames in os.walk(src_base, followlinks=True):
            rel = Path(cur_dir).relative_to(src_base)
            target_dir = dst_base / rel if rel != Path(".") else dst_base
            target_dir.mkdir(parents=True, exist_ok=True)
            for fname in filenames:
                if fname in skip_names and rel == Path(".") and src_base == snap_dir:
                    continue
                src_f = (Path(cur_dir) / fname).resolve()
                dst_f = target_dir / fname
                if dst_f.exists() and not overwrite:
                    continue
                fd, tmp_name = tempfile.mkstemp(prefix=f".{fname}.", dir=str(target_dir))
                os.close(fd)
                tmp_p = Path(tmp_name)
                try:
                    tmp_p.unlink(missing_ok=True)
                    try:
                        os.link(src_f, tmp_p)
                    except OSError:
                        shutil.copy2(src_f, tmp_p)
                    os.replace(tmp_p, dst_f)
                finally:
                    if tmp_p.exists():
                        tmp_p.unlink(missing_ok=True)

    return dst_root


def copy_tokenizer_files(
    src_dir: Path,
    dst_dir: Path,
    filenames: Sequence[str] = DEFAULT_TOKENIZER_FILES,
) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for fname in filenames:
        src = src_dir / fname
        if src.exists():
            dst = dst_dir / fname
            shutil.copy2(src, dst)
            copied.append(dst)
    return copied


def hf_hub_roots() -> tuple[Path, ...]:
    """Return deduplicated local Hugging Face Hub cache roots without importing ``huggingface_hub``."""
    roots: list[Path] = []
    hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hub_cache:
        roots.append(Path(hub_cache).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    deduped: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root not in seen:
            seen.add(root)
            deduped.append(root)
    return tuple(deduped)


def is_complete_model_dir(
    path: Path | str,
    *,
    required_files: Sequence[str] = ("config.json", "tokenizer.json"),
    require_safetensors: bool = True,
) -> bool:
    """Return True when ``path`` is a directory containing all ``required_files`` and optional ``*.safetensors``."""
    root = Path(path)
    if not root.is_dir():
        return False
    for req in required_files:
        if not (root / req).is_file():
            return False
    if require_safetensors and not any(root.glob("*.safetensors")):
        return False
    return True


def find_local_hf_snapshot(
    repo_id: str,
    *,
    validator: Callable[[Path], bool] | None = None,
) -> Path | None:
    """Find a locally cached Hugging Face snapshot for ``repo_id`` without triggering network I/O."""
    slug = "models--" + repo_id.replace("/", "--")
    check_fn = validator if validator is not None else is_complete_model_dir
    for hub_root in hf_hub_roots():
        hub_snaps = hub_root / slug / "snapshots"
        if hub_snaps.is_dir():
            for snap in reversed(sorted(s for s in hub_snaps.iterdir() if s.is_dir())):
                if check_fn(snap):
                    return snap.resolve()
    return None


def compute_file_sha256(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file in chunks and return its lowercase SHA-256 hex digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def core_model_manifest_files(
    model_dir: Path | str,
    *,
    fixed_files: Sequence[str] = ("config.json", "tokenizer.json", "model.safetensors.index.json"),
) -> list[str]:
    """Return sorted relative core model filenames to include in a SHA-256 manifest."""
    root = Path(model_dir)
    names: list[str] = []
    for fixed in fixed_files:
        if (root / fixed).is_file():
            names.append(fixed)
    for st in sorted(root.glob("*.safetensors")):
        if st.is_file():
            names.append(st.name)
    return sorted(dict.fromkeys(names))


def write_model_sha256_manifest(
    model_dir: Path | str,
    *,
    source_repo: str | None = None,
    recipe: Mapping[str, Any] | None = None,
    manifest_name: str = DEFAULT_SHA256_MANIFEST_FILENAME,
    complete_validator: Callable[[Path], bool] | None = None,
) -> Path:
    """Compute SHA-256 checksums for core model files and atomically write ``sha256_manifest.json`` (`fs-ahy3`)."""
    root = Path(model_dir).expanduser().resolve()
    validator = complete_validator if complete_validator is not None else is_complete_model_dir
    if not validator(root):
        raise FileNotFoundError(f"Cannot write SHA-256 manifest for incomplete model directory: {root}")
    rel_files = core_model_manifest_files(root)
    files_map = {rel: compute_file_sha256(root / rel) for rel in rel_files}
    payload: dict[str, Any] = {
        "schema_version": 1,
        "files": files_map,
    }
    if source_repo is not None:
        payload["source_repo"] = source_repo
    if recipe is not None:
        payload["recipe"] = dict(recipe)
    manifest_path = root / manifest_name
    fd, tmp_name = tempfile.mkstemp(prefix=f".{manifest_name}.", suffix=".tmp", dir=str(root))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_path, manifest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return manifest_path


def verify_model_sha256_manifest(
    model_dir: Path | str,
    *,
    expected_hashes: Mapping[str, str] | None = None,
    require_manifest: bool = False,
    manifest_name: str = DEFAULT_SHA256_MANIFEST_FILENAME,
    complete_validator: Callable[[Path], bool] | None = None,
) -> dict[str, Any]:
    """Opt-in SHA-256 verification of core model files against ``expected_hashes`` or ``sha256_manifest.json``.

    Rejects path traversal and symlinks escaping ``model_dir``. Kept strictly opt-in at model load time
    so default model loads remain ``<= 500 ms``.
    """
    root = Path(model_dir).expanduser().resolve()
    validator = complete_validator if complete_validator is not None else is_complete_model_dir
    complete = bool(validator(root))
    manifest_path = root / manifest_name
    manifest_present = manifest_path.is_file()

    expected_map: dict[str, str] = {}
    if expected_hashes is not None:
        expected_map = {str(k): str(v).strip().lower() for k, v in expected_hashes.items()}
    elif manifest_present:
        try:
            raw_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {
                "ok": False,
                "verified": False,
                "manifest_present": True,
                "checked_files": 0,
                "mismatches": [],
                "missing": [],
                "digests": {},
                "error": f"Failed to parse {manifest_name}: {exc}",
            }
        raw_files = raw_doc.get("files") if isinstance(raw_doc, Mapping) else None
        if not isinstance(raw_files, Mapping) or not raw_files:
            return {
                "ok": False,
                "verified": False,
                "manifest_present": True,
                "checked_files": 0,
                "mismatches": [],
                "missing": [],
                "digests": {},
                "error": f"Invalid or empty `files` mapping in {manifest_name}",
            }
        expected_map = {str(k): str(v).strip().lower() for k, v in raw_files.items()}
    else:
        if require_manifest:
            return {
                "ok": False,
                "verified": False,
                "manifest_present": False,
                "checked_files": 0,
                "mismatches": [],
                "missing": [manifest_name],
                "digests": {},
                "error": f"{manifest_name} not found in {root}",
            }
        return {
            "ok": complete,
            "verified": False,
            "manifest_present": False,
            "checked_files": 0,
            "mismatches": [],
            "missing": [] if complete else ["incomplete_model_dir"],
            "digests": {},
        }

    missing: list[str] = []
    mismatches: list[dict[str, str]] = []
    digests: dict[str, str] = {}
    for rel, exp in sorted(expected_map.items()):
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            mismatches.append({"file": rel, "expected": exp, "actual": "<invalid-path>"})
            continue
        target = (root / rel_path).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            mismatches.append({"file": rel, "expected": exp, "actual": "<outside-model-dir>"})
            continue
        if not target.is_file():
            missing.append(rel)
            continue
        actual = compute_file_sha256(target)
        digests[rel] = actual
        if actual != exp:
            mismatches.append({"file": rel, "expected": exp, "actual": actual})

    ok = complete and len(expected_map) > 0 and not missing and not mismatches
    return {
        "ok": ok,
        "verified": ok,
        "manifest_present": manifest_present,
        "checked_files": len(digests),
        "mismatches": mismatches,
        "missing": missing,
        "digests": digests,
    }


__all__ = [
    "DEFAULT_SHA256_MANIFEST_FILENAME",
    "DEFAULT_TOKENIZER_FILES",
    "compute_file_sha256",
    "copy_tokenizer_files",
    "core_model_manifest_files",
    "find_local_hf_snapshot",
    "hf_hub_roots",
    "is_complete_model_dir",
    "is_hf_offline",
    "materialize_hf_snapshot",
    "resolve_hf_model_dir",
    "verify_model_sha256_manifest",
    "write_model_sha256_manifest",
]
