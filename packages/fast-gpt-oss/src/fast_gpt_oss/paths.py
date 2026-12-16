"""Filesystem and HuggingFace checkpoint path resolution for `fast-gpt-oss`."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from fast_shared.hf import resolve_hf_model_dir
from fast_shared.paths import resolve_home_dir

DEFAULT_HF_REPO = "mlx-community/gpt-oss-20b-MXFP4-Q8"
FALLBACK_HF_REPO = "mlx-community/gpt-oss-20b-MXFP4-Q4"
DEFAULT_120B_HF_REPO = "mlx-community/gpt-oss-120b-mxfp4-bf16"


def _looks_like_hf_repo_id(text: str) -> bool:
    """Return True if `text` looks like an `org/model` HuggingFace repo ID rather than a local path."""
    s = text.strip()
    if not s or s.startswith(("/", ".", "~")):
        return False
    parts = s.split("/")
    if len(parts) != 2:
        return False
    return all(part and part not in (".", "..") for part in parts)


def _missing_indexed_shards(path: Path) -> list[str] | None:
    """If `model.safetensors.index.json` exists, return list of missing/invalid shard names; else None."""
    idx_path = path / "model.safetensors.index.json"
    if not idx_path.is_file():
        return None
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map")
    except Exception:
        return ["<corrupt model.safetensors.index.json>"]
    if not isinstance(weight_map, dict) or not weight_map:
        return ["<empty weight_map>"]
    missing: list[str] = []
    seen: set[str] = set()
    for raw_name in weight_map.values():
        sname = str(raw_name)
        if sname in seen:
            continue
        seen.add(sname)
        sp = Path(sname)
        if sp.is_absolute() or ".." in sp.parts or sp.suffix != ".safetensors":
            missing.append(sname)
            continue
        if not (path / sname).is_file():
            missing.append(sname)
    return missing


def _is_complete_model_dir(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    missing_idx = _missing_indexed_shards(path)
    if missing_idx is not None:
        return len(missing_idx) == 0
    return any(path.glob("*.safetensors"))


@dataclass(frozen=True)
class GptOssPaths:
    home: Path
    tokenizer_dir: Path
    vocab_remap_npz: Path
    local_hf_dir: Path
    local_120b_dir: Path | None = None

    def resolve_model_dir(
        self,
        model_dir: str | Path | None = None,
        *,
        repo_id: str = DEFAULT_HF_REPO,
        local_files_only: bool = True,
    ) -> Path:
        if model_dir is not None:
            raw_str = str(model_dir)
            p = Path(model_dir).expanduser().resolve()
            if _is_complete_model_dir(p):
                return p
            if isinstance(model_dir, str) and not p.exists() and _looks_like_hf_repo_id(raw_str):
                return self.resolve_model_dir(
                    None,
                    repo_id=raw_str,
                    local_files_only=local_files_only,
                )
            if local_files_only and (
                "gpt-oss-20b-MXFP4-Q8" in raw_str or "gpt-oss-20b-MXFP4-Q8" in str(p)
            ):
                if _is_complete_model_dir(self.local_hf_dir):
                    return self.local_hf_dir
                try:
                    fb = resolve_hf_model_dir(None, FALLBACK_HF_REPO, local_files_only=True)
                    if _is_complete_model_dir(fb):
                        return fb
                except Exception:
                    pass
            if not (p / "config.json").exists():
                raise FileNotFoundError(f"Missing config.json in model_dir={p}")
            missing_idx = _missing_indexed_shards(p)
            if missing_idx:
                raise FileNotFoundError(
                    f"Incomplete indexed checkpoint in model_dir={p}; missing/invalid shards: {missing_idx[:4]}"
                )
            if not any(p.glob("*.safetensors")):
                raise FileNotFoundError(f"Missing *.safetensors in model_dir={p}")
            return p

        # If caller passed a local packed/checkpoint directory path via `repo_id`, honor it directly.
        if repo_id and not _looks_like_hf_repo_id(repo_id):
            cand_local = Path(repo_id).expanduser().resolve()
            if cand_local.exists():
                return self.resolve_model_dir(cand_local, local_files_only=local_files_only)

        # Only short-circuit to `self.local_hf_dir` when requesting the default 20B repo (never hijack
        # explicit 120B or custom/packed `repo_id` requests onto a local 20B `artifacts/hf_model`!).
        if repo_id == DEFAULT_HF_REPO and _is_complete_model_dir(self.local_hf_dir):
            return self.local_hf_dir

        if (
            repo_id == DEFAULT_120B_HF_REPO
            and self.local_120b_dir is not None
            and _is_complete_model_dir(self.local_120b_dir)
        ):
            return self.local_120b_dir

        primary_err: Exception | None = None
        cand: Path | None = None
        try:
            cand = resolve_hf_model_dir(None, repo_id, local_files_only=local_files_only)
        except Exception as exc:
            primary_err = exc

        if cand is not None and (not local_files_only or _is_complete_model_dir(cand)):
            return cand

        if local_files_only and repo_id == DEFAULT_HF_REPO:
            try:
                fb = resolve_hf_model_dir(None, FALLBACK_HF_REPO, local_files_only=True)
                if _is_complete_model_dir(fb):
                    return fb
            except Exception:
                pass

        if primary_err is not None:
            raise primary_err
        if cand is not None:
            if repo_id == DEFAULT_HF_REPO:
                raise FileNotFoundError(
                    f"Incomplete local snapshot for {repo_id} at {cand} (missing config.json or *.safetensors) "
                    f"and fallback {FALLBACK_HF_REPO} is unavailable."
                )
            raise FileNotFoundError(
                f"Incomplete local snapshot for {repo_id} at {cand} (missing config.json or *.safetensors)."
            )
        raise FileNotFoundError(f"Unable to resolve model directory for repo_id={repo_id!r}")

    def resolve_tokenizer_json(
        self,
        model_dir: str | Path | None = None,
        *,
        repo_id: str = DEFAULT_HF_REPO,
        local_files_only: bool = True,
    ) -> Path:
        if model_dir is None and repo_id == DEFAULT_HF_REPO:
            cand = self.tokenizer_dir / "tokenizer.json"
            if cand.exists():
                return cand
        mdir = self.resolve_model_dir(model_dir, repo_id=repo_id, local_files_only=local_files_only)
        tok = mdir / "tokenizer.json"
        if tok.exists():
            return tok
        cand = self.tokenizer_dir / "tokenizer.json"
        if cand.exists():
            return cand
        raise FileNotFoundError(f"Missing tokenizer.json in {self.tokenizer_dir} or {mdir}")


def resolve_paths(home: str | Path | None = None) -> GptOssPaths:
    root = resolve_home_dir(
        __file__,
        env_var="FAST_GPT_OSS_HOME",
        cache_name="fast-gpt-oss",
        home=home,
        marker_dirs=("artifacts",),
    )
    art = root / "artifacts"
    return GptOssPaths(
        home=root,
        tokenizer_dir=art / "tokenizer",
        vocab_remap_npz=art / "vocab" / "o200k_remap_131072.npz",
        local_hf_dir=art / "hf_model",
        local_120b_dir=art / "hf_model_120b",
    )


__all__ = [
    "DEFAULT_120B_HF_REPO",
    "DEFAULT_HF_REPO",
    "FALLBACK_HF_REPO",
    "GptOssPaths",
    "resolve_paths",
]
