"""Thin, zero-MLX `ShapeManifestIR v2` dispatcher and legacy manifest bridge (`fs-i2d0`).

Provides one validated manifest schema (`shape_manifest.json`, `format_version=2`) and
exact decimal-GB UMA bucket accounting (`8/16/24/36/48 GB` at `78%`/`80%`) while
delegating all tensor/manifest loading to the existing shipped codec modules
(`l5_io`, `xort_io`, `e8_lattice`, `moe_xort_mixed_metal`) lazily on demand.

Security invariant: all discovered manifest JSON files (including legacy `l5`/`xort`/`e8`
manifests and `config.json`) must resolve to regular files strictly contained inside `root`
(or, for Hugging Face cache snapshots `<repo>/snapshots/<rev>`, flat non-symlink files inside
the sibling non-symlink `<repo>/blobs/` directory), opened via component-wise
`O_DIRECTORY | O_NOFOLLOW` `dir_fd` traversal and `O_NOFOLLOW`, bounded to 16 MiB, and parsed
without duplicate keys or `NaN`/`Infinity`. Outside HF sibling `blobs/`, in-root symlinks are
rejected unless `allow_symlinks=True` is passed explicitly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import errno
import json
import os
from pathlib import Path
import re
import stat
from typing import Any
import uuid

SHAPE_MANIFEST_FILENAME: str = "shape_manifest.json"
SHAPE_MANIFEST_FORMAT_VERSION: int = 2
DECIMAL_UMA_BUCKETS_GB: tuple[int, ...] = (8, 16, 24, 36, 48)
DEFAULT_UMA_POLICY_PCTS: tuple[int, ...] = (78, 80)

SHIPPED_V1_CODECS: frozenset[str] = frozenset(
    {
        "l5_box_g64",
        "l5_d8_g128_3bpw",
        "l5_d8_g128_4bpw",
        "xort_g128",
        "xort3_g128",
        "e8",
        "affine_q4_g64",
        "affine_q4_g128",
        "affine_q6_g64",
        "affine_q8_g64",
        "affine_q8_g128",
        "mxfp4",
        "bf16",
        "fp16",
        "omx_xort_v1",
    }
)
VALID_KV_MODES_V2: frozenset[str] = frozenset({"bf16", "q8", "q4_quarot"})
EXPERIMENTAL_KV_MODES_V2: frozenset[str] = frozenset({"q3_lm", "carrier_kv"})
VALID_GDN_MODES_V2: frozenset[str] = frozenset({"fp32", "int8_blk32", "int8_ef4"})
KILLED_CODECS: frozenset[str] = frozenset(
    {"bw16", "bw16_r3", "bw16_r4", "ec_e8", "pair_tans", "hidm_16d"}
)
VALID_SHAPE_KINDS: tuple[str, ...] = ("dense", "moe", "mixed")
VALID_SOURCE_KINDS: tuple[str, ...] = (
    "shape_v2",
    "legacy_l5",
    "legacy_xort",
    "legacy_e8",
    "legacy_omx",
)

_L5_D8_CODECS: frozenset[str] = frozenset({"l5_d8_g128_3bpw", "l5_d8_g128_4bpw"})
_L5_CODECS: frozenset[str] = frozenset({"l5_box_g64"}) | _L5_D8_CODECS
_XORT_CODECS: frozenset[str] = frozenset({"xort_g128", "xort3_g128"})
_CODEC_ALIASES: dict[str, str] = {"xort2_g128": "xort_g128"}
_MOE_FORMAT_ALIASES: frozenset[str] = frozenset(
    {"xort2_g128", "xort3", "xort3_l12", "xort3_g128_v1", "q4_g64", "affine_q4", "q4"}
)
_MOE_HOT_NONE_ALIASES: frozenset[str] = frozenset({"none", "uniform", "uniform_xort", "xort"})
_MAX_MANIFEST_BYTES: int = 16 << 20
_ASCII_UINT_RE: re.Pattern[str] = re.compile(r"0|[1-9][0-9]*")
_STD_QUANT_SPECS: dict[str, tuple[int, int, str]] = {
    "affine_q4_g64": (4, 64, "affine"),
    "affine_q4_g128": (4, 128, "affine"),
    "affine_q6_g64": (6, 64, "affine"),
    "affine_q8_g64": (8, 64, "affine"),
    "affine_q8_g128": (8, 128, "affine"),
    "mxfp4": (4, 32, "mxfp4"),
}
_STRIP_PREFIXES: tuple[str, ...] = (
    "language_model.model.",
    "model.language_model.",
    "model.",
)


def _normalize_shape_stem(key_prefix: str) -> str:
    s = str(key_prefix).strip()
    for pfx in _STRIP_PREFIXES:
        if s.startswith(pfx):
            return s[len(pfx) :]
    return s


def _validate_int_not_bool(value: Any, field_name: str, *, context: str = "") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        suffix = f" in {context}" if context else ""
        raise ValueError(f"Expected integer for {field_name}{suffix}, got {value!r}")
    return int(value)


def _parse_layer_index(raw_key: Any, *, field_name: str, context: str = "") -> int:
    suffix = f" in {context}" if context else ""
    if isinstance(raw_key, bool):
        raise ValueError(f"Invalid layer index {raw_key!r} for {field_name}{suffix}")
    if isinstance(raw_key, int):
        if raw_key < 0:
            raise ValueError(f"Negative layer index {raw_key} for {field_name}{suffix}")
        return int(raw_key)
    if isinstance(raw_key, str) and _ASCII_UINT_RE.fullmatch(raw_key) is not None:
        return int(raw_key)
    raise ValueError(f"Invalid layer index {raw_key!r} for {field_name}{suffix}")


def _validate_rel_path(
    rel: Any,
    *,
    field_name: str,
    require_safetensors: bool = True,
) -> str:
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        raise ValueError(f"Invalid relative path for {field_name}: {rel!r}")
    p = Path(rel)
    if p.is_absolute() or p.drive or ".." in p.parts:
        raise ValueError(f"Path traversal or absolute path rejected for {field_name}: {rel!r}")
    if require_safetensors:
        if p.suffix != ".safetensors" or p.name in ("", ".safetensors"):
            raise ValueError(
                f"Expected .safetensors filename for {field_name}, got {rel!r}"
            )
    elif not p.name or p.name in (".", ".."):
        raise ValueError(f"Invalid relative filename for {field_name}: {rel!r}")
    return rel


def _hf_snapshot_blobs_dir(root_res: Path) -> Path | None:
    """Return resolved sibling ``<repo>/blobs`` directory when ``root_res`` is ``<repo>/snapshots/<rev>``."""
    parent = root_res.parent
    repo_root = parent.parent
    if (
        parent.name != "snapshots"
        or repo_root == parent
        or repo_root == repo_root.parent
        or not root_res.name
    ):
        return None
    blobs_cand = repo_root / "blobs"
    if blobs_cand.is_symlink() or not blobs_cand.is_dir():
        return None
    return blobs_cand.resolve(strict=False)


def _is_strictly_within(base_res: Path, target_res: Path) -> bool:
    return (
        os.path.commonpath([str(base_res), str(target_res)]) == str(base_res)
        and target_res != base_res
    )


def _resolve_within_root(
    root: Path,
    rel: Any,
    *,
    field_name: str = "layer_files",
    require_safetensors: bool = True,
) -> tuple[Path, Path, bool]:
    """Resolve ``rel`` once against ``root``; return ``(root_res, target_res, is_hf_blob)``."""
    validated = _validate_rel_path(
        rel, field_name=field_name, require_safetensors=require_safetensors
    )
    root_res = root.expanduser().resolve(strict=False)
    rel_parts = Path(validated).parts
    candidate = root_res.joinpath(*rel_parts)
    target_res = candidate.resolve(strict=False)
    if _is_strictly_within(root_res, target_res):
        return root_res, target_res, False
    blobs_res = _hf_snapshot_blobs_dir(root_res)
    if blobs_res is not None and target_res.parent == blobs_res:
        # Require a direct single-hop symlink from a non-symlink parent inside the snapshot
        # straight to a flat, non-symlink entry inside sibling `<repo>/blobs/`.
        cur = root_res
        for part in rel_parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Symlinked intermediate directory escapes manifest root for {field_name}: {rel!r}")
        if not candidate.is_symlink():
            raise ValueError(f"Path for {field_name} escapes manifest root: {rel!r}")
        hop_raw = Path(os.readlink(candidate))
        hop_abs = hop_raw if hop_raw.is_absolute() else (candidate.parent / hop_raw)
        hop_norm = Path(os.path.normpath(str(hop_abs)))
        if hop_norm.parent != blobs_res or hop_norm.name != target_res.name or hop_norm.is_symlink():
            raise ValueError(
                f"Chained or nested symlink rejected in HF blobs for {field_name}: {rel!r}"
            )
        return root_res, target_res, True
    raise ValueError(f"Path for {field_name} escapes manifest root: {rel!r}")


def _ensure_within_root(
    root: Path,
    rel: Any,
    *,
    field_name: str = "layer_files",
    require_safetensors: bool = True,
) -> Path:
    _, target_res, _ = _resolve_within_root(
        root, rel, field_name=field_name, require_safetensors=require_safetensors
    )
    return target_res


def _validate_codec(
    codec: Any,
    *,
    allow_experimental: bool = False,
    context: str = "",
) -> str:
    suffix = f" in {context}" if context else ""
    if not isinstance(codec, str) or not codec.strip():
        raise ValueError(f"Invalid codec {codec!r}{suffix}: expected non-empty string")
    norm = _CODEC_ALIASES.get(codec.strip().lower(), codec.strip().lower())
    if norm in KILLED_CODECS:
        raise ValueError(
            f"Codec {norm!r} is killed (see dead-ends-registry.md Row 267){suffix}"
        )
    if norm not in SHIPPED_V1_CODECS and not allow_experimental:
        raise ValueError(
            f"Unshipped codec {norm!r}{suffix}; expected one of {sorted(SHIPPED_V1_CODECS)} "
            "(or pass allow_experimental=True)"
        )
    return norm


def _validate_kv_mode(
    mode: Any,
    *,
    allow_experimental: bool = False,
    context: str = "",
) -> str:
    suffix = f" in {context}" if context else ""
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError(f"Invalid kv_mode {mode!r}{suffix}: expected non-empty string")
    norm = mode.strip().lower()
    if norm in VALID_KV_MODES_V2:
        return norm
    if allow_experimental and norm in EXPERIMENTAL_KV_MODES_V2:
        return norm
    raise ValueError(
        f"Unsupported kv_mode {norm!r}{suffix}; expected one of {sorted(VALID_KV_MODES_V2)} "
        "(< q4 key demotion is disallowed)"
    )


def _validate_gdn_mode(mode: Any, *, context: str = "") -> str:
    suffix = f" in {context}" if context else ""
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError(f"Invalid gdn_mode {mode!r}{suffix}: expected non-empty string")
    norm = mode.strip().lower()
    if norm not in VALID_GDN_MODES_V2:
        raise ValueError(
            f"Unsupported gdn_mode {norm!r}{suffix}; expected one of {sorted(VALID_GDN_MODES_V2)}"
        )
    return norm


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """`json.loads` `object_pairs_hook` rejecting duplicate keys in manifests."""
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key {k!r}")
        obj[k] = v
    return obj


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is disallowed")


def _open_regular_nofollow_at(
    base_dir: Path,
    rel_parts: tuple[str, ...],
    *,
    filename: str,
) -> int:
    """Pin ``base_dir`` and traverse ``rel_parts`` component-by-component with ``O_NOFOLLOW``."""
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    dir_fd = -1
    try:
        dir_fd = os.open(str(base_dir), dir_flags)
        for part in rel_parts[:-1]:
            nxt_fd = os.open(part, dir_flags, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = nxt_fd
        return os.open(rel_parts[-1], file_flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK):
            raise ValueError(f"Symlink rejected for manifest file {filename!r}") from exc
        raise
    finally:
        if dir_fd >= 0:
            os.close(dir_fd)


def _read_json_object_strict(
    root: Path,
    filename: str,
    *,
    max_bytes: int = _MAX_MANIFEST_BYTES,
    allow_symlinks: bool = False,
) -> dict[str, Any]:
    """Open and parse a regular JSON object strictly contained inside `root` (or HF sibling `blobs/`)."""
    if not isinstance(allow_symlinks, bool):
        raise TypeError(f"allow_symlinks must be a bool, got {type(allow_symlinks).__name__}")
    root_res, target_res, is_hf_blob = _resolve_within_root(
        root, filename, field_name=filename, require_safetensors=False
    )
    # Resolve once, then pin the resolved ancestor directory and step component-by-component
    # with O_DIRECTORY | O_NOFOLLOW via dir_fd so neither intermediate directories (including
    # sibling `blobs/`) nor the target file can be swapped for a symlink before open.
    # (For `is_hf_blob` / `allow_symlinks=True`, the symlink pointer itself was resolved once above.)
    if is_hf_blob:
        base_dir = root_res.parent.parent
        rel_parts: tuple[str, ...] = ("blobs", target_res.name)
    elif allow_symlinks:
        base_dir = root_res
        rel_parts = target_res.relative_to(root_res).parts
    else:
        base_dir = root_res
        rel_parts = Path(filename).parts
    fd = _open_regular_nofollow_at(base_dir, rel_parts, filename=filename)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular file for {filename!r}")
        if st.st_size > max_bytes:
            raise ValueError(
                f"Manifest {filename!r} size ({st.st_size} B) exceeds limit ({max_bytes} B)"
            )
        with os.fdopen(fd, "rb") as fp:
            fd = -1
            data = fp.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"Manifest {filename!r} exceeds size limit ({max_bytes} B)")
    try:
        raw = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {filename!r}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid {filename!r}: expected JSON object")
    return raw


def _validate_moe_tier_format(
    value: Any,
    *,
    field_name: str,
    allow_none: bool,
    allow_experimental: bool,
    context: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid {field_name}={value!r} in {context}: expected non-empty string")
    norm = value.strip().lower()
    if norm in KILLED_CODECS:
        raise ValueError(
            f"Codec {norm!r} is killed (see dead-ends-registry.md Row 267) in {context}:{field_name}"
        )
    if allow_none and norm in _MOE_HOT_NONE_ALIASES:
        return norm
    if norm in SHIPPED_V1_CODECS or norm in _MOE_FORMAT_ALIASES or allow_experimental:
        return norm
    raise ValueError(f"Unsupported {field_name}={norm!r} in {context}")


def _sort_json_mapping(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sort_json_mapping(obj[k]) for k in sorted(obj, key=lambda x: str(x))}
    if isinstance(obj, list):
        return [_sort_json_mapping(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sort_json_mapping(v) for v in obj]
    return obj


@dataclass(frozen=True)
class ShapeManifestIR:
    """Unified validated manifest IR (`format_version=2`) across shipped dense and MoE codecs."""

    root: Path
    format_version: int = SHAPE_MANIFEST_FORMAT_VERSION
    source_kind: str = "shape_v2"
    kind: str = "mixed"
    default_codec: str = "bf16"
    layer_files: dict[int, str] = field(default_factory=dict)
    projection_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    moe_tiers: dict[int, dict[str, Any]] = field(default_factory=dict)
    layer_kv_modes: dict[int, str] = field(default_factory=dict)
    layer_gdn_modes: dict[int, str] = field(default_factory=dict)
    head_spec: dict[str, Any] = field(default_factory=dict)
    byte_accounting: dict[str, int] = field(default_factory=dict)
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def resolve_projection_spec(self, key_prefix: str) -> dict[str, Any]:
        """Resolve effective projection metadata for `key_prefix`, stripping common model prefixes."""
        norm = _normalize_shape_stem(key_prefix)
        override: Mapping[str, Any] | None = None
        for cand in (
            norm,
            key_prefix,
            f"model.{norm}",
            f"language_model.model.{norm}",
            f"model.language_model.{norm}",
        ):
            hit = self.projection_specs.get(cand)
            if hit is not None:
                override = hit
                break

        raw_eff = str(
            (override.get("codec") if override and "codec" in override else None)
            or self.default_codec
        ).strip().lower()
        eff_codec = _CODEC_ALIASES.get(raw_eff, raw_eff)
        spec: dict[str, Any] = {"codec": eff_codec}

        if eff_codec in _L5_CODECS:
            l5_def = self.extra_metadata.get("legacy_l5_defaults")
            if isinstance(l5_def, Mapping):
                for fld in (
                    "box_bits",
                    "symmetric",
                    "use_subgain",
                    "input_transform",
                    "rht_block_size",
                    "rht_seed",
                    "dual_grid",
                ):
                    if fld == "dual_grid" and eff_codec in _L5_D8_CODECS:
                        continue
                    if fld in l5_def:
                        spec[fld] = l5_def[fld]
        elif eff_codec in _XORT_CODECS:
            xort_def = self.extra_metadata.get("legacy_xort_defaults")
            if isinstance(xort_def, Mapping):
                if "L" in xort_def and eff_codec == "xort_g128":
                    spec["L"] = int(xort_def["L"])
                k_dims = xort_def.get("k_dims")
                if isinstance(k_dims, Mapping):
                    for cand in (
                        key_prefix,
                        norm,
                        f"model.{norm}",
                        f"language_model.model.{norm}",
                        f"model.language_model.{norm}",
                    ):
                        if cand in k_dims:
                            spec["k_dim"] = int(k_dims[cand])
                            break
        elif eff_codec == "e8":
            e8_def = self.extra_metadata.get("legacy_e8_defaults")
            if isinstance(e8_def, Mapping):
                for fld in ("bits", "symmetric", "compand_mode", "input_transform", "act"):
                    if fld in e8_def:
                        spec[fld] = e8_def[fld]

        if override is not None:
            spec.update(dict(override))
        raw_final = str(spec.get("codec", eff_codec)).strip().lower()
        spec["codec"] = _CODEC_ALIASES.get(raw_final, raw_final)
        return spec

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe, sorted-key dict representation excluding the local `root` path."""
        proj_out: dict[str, dict[str, Any]] = {}
        for raw_k in sorted(self.projection_specs, key=lambda k: (_normalize_shape_stem(k), str(k))):
            norm_k = _normalize_shape_stem(raw_k)
            if norm_k in proj_out:
                raise ValueError(
                    f"Duplicate normalized projection_specs key {norm_k!r} (from {raw_k!r})"
                )
            proj_out[norm_k] = _sort_json_mapping(self.projection_specs[raw_k])
        return {
            "byte_accounting": {str(k): int(v) for k, v in sorted(self.byte_accounting.items())},
            "default_codec": str(self.default_codec),
            "extra_metadata": _sort_json_mapping(self.extra_metadata),
            "format_version": int(self.format_version),
            "head_spec": _sort_json_mapping(self.head_spec),
            "kind": str(self.kind),
            "layer_files": {str(k): str(self.layer_files[k]) for k in sorted(self.layer_files)},
            "layer_gdn_modes": {
                str(k): str(self.layer_gdn_modes[k]) for k in sorted(self.layer_gdn_modes)
            },
            "layer_kv_modes": {
                str(k): str(self.layer_kv_modes[k]) for k in sorted(self.layer_kv_modes)
            },
            "moe_tiers": {
                str(k): _sort_json_mapping(self.moe_tiers[k]) for k in sorted(self.moe_tiers)
            },
            "projection_specs": proj_out,
            "source_kind": str(self.source_kind),
        }


def decimal_uma_cap_bytes(
    bucket_gb: int,
    policy_pct: int = 78,
    *,
    allow_custom_pct: bool = False,
) -> int:
    """Return exact integer-byte UMA cap `bucket_gb * 1_000_000_000 * policy_pct // 100` (decimal GB)."""
    gb = _validate_int_not_bool(bucket_gb, "bucket_gb")
    pct = _validate_int_not_bool(policy_pct, "policy_pct")
    if gb <= 0:
        raise ValueError(f"bucket_gb must be positive, got {gb}")
    if allow_custom_pct:
        if not (1 <= pct <= 100):
            raise ValueError(f"policy_pct must be in [1, 100], got {pct}")
    elif pct not in (78, 80):
        raise ValueError(
            f"policy_pct must be 78 or 80 (got {pct}); pass allow_custom_pct=True to override"
        )
    return (gb * 1_000_000_000 * pct) // 100


def evaluate_decimal_uma_buckets(
    peak_bytes: int,
    *,
    buckets_gb: Sequence[int] = DECIMAL_UMA_BUCKETS_GB,
    policy_pcts: Sequence[int] = DEFAULT_UMA_POLICY_PCTS,
    allow_custom_pct: bool = False,
) -> dict[str, dict[str, Any]]:
    """Evaluate `peak_bytes` against decimal-GB UMA buckets, distinguishing decimal `GB` from `GiB`."""
    peak = _validate_int_not_bool(peak_bytes, "peak_bytes")
    if peak < 0:
        raise ValueError(f"peak_bytes must be non-negative, got {peak}")
    if not buckets_gb:
        raise ValueError("buckets_gb must be non-empty")
    if not policy_pcts:
        raise ValueError("policy_pcts must be non-empty")

    result: dict[str, dict[str, Any]] = {}
    for raw_gb in buckets_gb:
        gb = _validate_int_not_bool(raw_gb, "bucket_gb")
        if gb <= 0:
            raise ValueError(f"bucket_gb must be positive, got {gb}")
        policies: dict[str, dict[str, Any]] = {}
        for raw_pct in policy_pcts:
            pct = _validate_int_not_bool(raw_pct, "policy_pct")
            cap = decimal_uma_cap_bytes(gb, pct, allow_custom_pct=allow_custom_pct)
            policies[f"{pct}%"] = {
                "policy_pct": pct,
                "cap_bytes": cap,
                "fits": peak <= cap,
                "headroom_bytes": cap - peak,
            }
        decimal_bytes = gb * 1_000_000_000
        result[f"{gb}GB"] = {
            "bucket_gb": gb,
            "bucket_bytes": decimal_bytes,
            "binary_gib_bytes": gb << 30,
            "peak_bytes": peak,
            "policies": policies,
        }
    return result


def _parse_shape_v2_file(
    root: Path,
    manifest_path: Path,
    *,
    layers: Sequence[int] | None,
    allow_experimental: bool,
    allow_symlinks: bool = False,
) -> ShapeManifestIR:
    ctx = str(manifest_path.name)
    raw = _read_json_object_strict(root, ctx, allow_symlinks=allow_symlinks)
    if "format_version" not in raw:
        raise ValueError(f"Missing required 'format_version' in {ctx}")
    fmt_ver = _validate_int_not_bool(raw["format_version"], "format_version", context=ctx)
    if fmt_ver != SHAPE_MANIFEST_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported format_version={fmt_ver} in {ctx}; "
            f"expected {SHAPE_MANIFEST_FORMAT_VERSION}"
        )

    source_kind = str(raw.get("source_kind", "shape_v2"))
    if source_kind not in VALID_SOURCE_KINDS:
        raise ValueError(
            f"Unsupported source_kind={source_kind!r} in {ctx}; expected one of {VALID_SOURCE_KINDS}"
        )
    kind = str(raw.get("kind", "mixed"))
    if kind not in VALID_SHAPE_KINDS:
        raise ValueError(
            f"Unsupported kind={kind!r} in {ctx}; expected one of {VALID_SHAPE_KINDS}"
        )
    default_codec = _validate_codec(
        raw.get("default_codec", "bf16"),
        allow_experimental=allow_experimental,
        context=f"{ctx}:default_codec",
    )

    raw_files = raw.get("layer_files")
    parsed_files: dict[int, str] = {}
    if raw_files is not None:
        if not isinstance(raw_files, dict):
            raise ValueError(f"Invalid 'layer_files' in {ctx}: expected JSON object")
        for k, v in raw_files.items():
            li = _parse_layer_index(k, field_name="layer_files", context=ctx)
            if li in parsed_files:
                raise ValueError(f"Duplicate layer index {li} in layer_files of {ctx}")
            rel = _validate_rel_path(v, field_name=f"layer_files[{li}]", require_safetensors=True)
            _ensure_within_root(root, rel, field_name=f"layer_files[{li}]", require_safetensors=True)
            parsed_files[li] = rel

    want: set[int] | None = None
    if layers is not None:
        want = {_validate_int_not_bool(i, "layers", context=ctx) for i in layers}
        parsed_files = {li: rel for li, rel in parsed_files.items() if li in want}

    for li, rel in sorted(parsed_files.items()):
        fp = _ensure_within_root(root, rel, field_name=f"layer_files[{li}]", require_safetensors=True)
        if not fp.is_file():
            raise FileNotFoundError(f"Missing layer {li} safetensors file: {rel!r}")

    raw_proj = raw.get("projection_specs")
    proj_specs: dict[str, dict[str, Any]] = {}
    if raw_proj is not None:
        if not isinstance(raw_proj, dict):
            raise ValueError(f"Invalid 'projection_specs' in {ctx}: expected JSON object")
        for raw_stem, raw_entry in raw_proj.items():
            if not isinstance(raw_entry, Mapping):
                raise ValueError(
                    f"Invalid projection_specs[{raw_stem!r}] in {ctx}: expected JSON object"
                )
            norm_stem = _normalize_shape_stem(str(raw_stem))
            if norm_stem in proj_specs:
                raise ValueError(
                    f"Duplicate normalized projection_specs key {norm_stem!r} "
                    f"(from {raw_stem!r}) in {ctx}"
                )
            entry = dict(raw_entry)
            if "codec" in entry:
                entry["codec"] = _validate_codec(
                    entry["codec"],
                    allow_experimental=allow_experimental,
                    context=f"{ctx}:projection_specs[{norm_stem!r}]",
                )
            proj_specs[norm_stem] = entry

    raw_moe = raw.get("moe_tiers")
    moe_tiers: dict[int, dict[str, Any]] = {}
    if raw_moe is not None:
        if not isinstance(raw_moe, dict):
            raise ValueError(f"Invalid 'moe_tiers' in {ctx}: expected JSON object")
        seen_moe_layers: set[int] = set()
        for k, raw_tier in raw_moe.items():
            li = _parse_layer_index(k, field_name="moe_tiers", context=ctx)
            if li in seen_moe_layers:
                raise ValueError(f"Duplicate layer index {li} in moe_tiers of {ctx}")
            seen_moe_layers.add(li)
            if not isinstance(raw_tier, Mapping):
                raise ValueError(f"Invalid moe_tiers[{li}] in {ctx}: expected JSON object")
            tier = dict(raw_tier)
            t_ctx = f"{ctx}:moe_tiers[{li}]"
            perm = tier.get("permutation_file")
            if perm is not None:
                _ensure_within_root(
                    root,
                    perm,
                    field_name=f"moe_tiers[{li}].permutation_file",
                    require_safetensors=False,
                )
            if "hot_format" in tier and tier["hot_format"] is not None:
                tier["hot_format"] = _validate_moe_tier_format(
                    tier["hot_format"],
                    field_name="hot_format",
                    allow_none=True,
                    allow_experimental=allow_experimental,
                    context=t_ctx,
                )
            if "cold_format" in tier and tier["cold_format"] is not None:
                tier["cold_format"] = _validate_moe_tier_format(
                    tier["cold_format"],
                    field_name="cold_format",
                    allow_none=False,
                    allow_experimental=allow_experimental,
                    context=t_ctx,
                )
            n_hot_val: int | None = None
            if "n_hot" in tier and tier["n_hot"] is not None:
                n_hot_val = _validate_int_not_bool(tier["n_hot"], "n_hot", context=t_ctx)
                if n_hot_val < 0:
                    raise ValueError(f"Negative n_hot={n_hot_val} in {t_ctx}")
                tier["n_hot"] = n_hot_val
            num_exp_val: int | None = None
            if "num_experts" in tier and tier["num_experts"] is not None:
                num_exp_val = _validate_int_not_bool(tier["num_experts"], "num_experts", context=t_ctx)
                if num_exp_val < 0:
                    raise ValueError(f"Negative num_experts={num_exp_val} in {t_ctx}")
                tier["num_experts"] = num_exp_val
            if n_hot_val is not None and num_exp_val is not None and n_hot_val > num_exp_val:
                raise ValueError(f"n_hot={n_hot_val} exceeds num_experts={num_exp_val} in {t_ctx}")
            if "xort_L" in tier and tier["xort_L"] is not None:
                xl_val = _validate_int_not_bool(tier["xort_L"], "xort_L", context=t_ctx)
                if xl_val < 1:
                    raise ValueError(f"xort_L must be >= 1, got {xl_val} in {t_ctx}")
                tier["xort_L"] = xl_val
            if want is None or li in want:
                moe_tiers[li] = tier

    raw_kv = raw.get("layer_kv_modes")
    layer_kv_modes: dict[int, str] = {}
    if raw_kv is not None:
        if not isinstance(raw_kv, dict):
            raise ValueError(f"Invalid 'layer_kv_modes' in {ctx}: expected JSON object")
        for k, v in raw_kv.items():
            li = _parse_layer_index(k, field_name="layer_kv_modes", context=ctx)
            if li in layer_kv_modes:
                raise ValueError(f"Duplicate layer index {li} in layer_kv_modes of {ctx}")
            layer_kv_modes[li] = _validate_kv_mode(
                v, allow_experimental=allow_experimental, context=f"{ctx}:layer_kv_modes[{li}]"
            )

    raw_gdn = raw.get("layer_gdn_modes")
    layer_gdn_modes: dict[int, str] = {}
    if raw_gdn is not None:
        if not isinstance(raw_gdn, dict):
            raise ValueError(f"Invalid 'layer_gdn_modes' in {ctx}: expected JSON object")
        for k, v in raw_gdn.items():
            li = _parse_layer_index(k, field_name="layer_gdn_modes", context=ctx)
            if li in layer_gdn_modes:
                raise ValueError(f"Duplicate layer index {li} in layer_gdn_modes of {ctx}")
            layer_gdn_modes[li] = _validate_gdn_mode(
                v, context=f"{ctx}:layer_gdn_modes[{li}]"
            )

    raw_head = raw.get("head_spec")
    head_spec: dict[str, Any] = {}
    if raw_head is not None:
        if not isinstance(raw_head, dict):
            raise ValueError(f"Invalid 'head_spec' in {ctx}: expected JSON object")
        head_spec = dict(raw_head)
        for hkey in ("hi4_file", "lo4_file"):
            hval = head_spec.get(hkey)
            if hval is not None:
                _ensure_within_root(
                    root, hval, field_name=f"head_spec.{hkey}", require_safetensors=True
                )
        bw_nested = head_spec.get("bitwoven_lm_head")
        if bw_nested is not None:
            if not isinstance(bw_nested, Mapping):
                raise ValueError(
                    f"Invalid head_spec.bitwoven_lm_head in {ctx}: expected JSON object"
                )
            for hkey in ("hi4_file", "lo4_file"):
                hval = bw_nested.get(hkey)
                if hval is not None:
                    _ensure_within_root(
                        root,
                        hval,
                        field_name=f"head_spec.bitwoven_lm_head.{hkey}",
                        require_safetensors=True,
                    )

    raw_bytes = raw.get("byte_accounting")
    byte_accounting: dict[str, int] = {}
    if raw_bytes is not None:
        if not isinstance(raw_bytes, dict):
            raise ValueError(f"Invalid 'byte_accounting' in {ctx}: expected JSON object")
        for k, v in raw_bytes.items():
            iv = _validate_int_not_bool(v, f"byte_accounting[{k!r}]", context=ctx)
            if iv < 0:
                raise ValueError(f"Negative byte count {iv} for byte_accounting[{k!r}] in {ctx}")
            byte_accounting[str(k)] = iv

    raw_extra = raw.get("extra_metadata")
    extra_metadata: dict[str, Any] = {}
    if raw_extra is not None:
        if not isinstance(raw_extra, dict):
            raise ValueError(f"Invalid 'extra_metadata' in {ctx}: expected JSON object")
        extra_metadata = dict(raw_extra)

    return ShapeManifestIR(
        root=root,
        format_version=SHAPE_MANIFEST_FORMAT_VERSION,
        source_kind=source_kind,
        kind=kind,
        default_codec=default_codec,
        layer_files=dict(sorted(parsed_files.items())),
        projection_specs=proj_specs,
        moe_tiers=dict(sorted(moe_tiers.items())),
        layer_kv_modes=dict(sorted(layer_kv_modes.items())),
        layer_gdn_modes=dict(sorted(layer_gdn_modes.items())),
        head_spec=head_spec,
        byte_accounting=byte_accounting,
        extra_metadata=extra_metadata,
    )


def discover_shape_manifest(
    directory: str | Path,
    *,
    layers: Sequence[int] | None = None,
    allow_experimental: bool = False,
    allow_symlinks: bool = False,
) -> ShapeManifestIR:
    """Auto-discover `shape_manifest.json` or legacy `l5`/`xort`/`e8`/`omx_xort` manifests."""
    if not isinstance(allow_symlinks, bool):
        raise TypeError(f"allow_symlinks must be a bool, got {type(allow_symlinks).__name__}")
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Manifest directory does not exist: {root}")

    v2_path = root / SHAPE_MANIFEST_FILENAME
    if os.path.lexists(v2_path):
        return _parse_shape_v2_file(
            root,
            v2_path,
            layers=layers,
            allow_experimental=allow_experimental,
            allow_symlinks=allow_symlinks,
        )

    l5_path = root / "l5_manifest.json"
    if os.path.lexists(l5_path):
        _read_json_object_strict(root, "l5_manifest.json", allow_symlinks=allow_symlinks)
        from .l5_io import discover_l5_layer_files

        l5 = discover_l5_layer_files(root, layers=layers)
        default_codec = _validate_codec(
            l5.codec, allow_experimental=allow_experimental, context="l5_manifest.json"
        )
        for li, rel in l5.layer_files.items():
            _ensure_within_root(l5.root, rel, field_name=f"layer_files[{li}]", require_safetensors=True)
        proj_specs: dict[str, dict[str, Any]] = {}
        for raw_stem, raw_entry in l5.projection_specs.items():
            norm = _normalize_shape_stem(raw_stem)
            if norm in proj_specs:
                raise ValueError(
                    f"Duplicate normalized projection_specs key {norm!r} in l5_manifest.json"
                )
            entry = dict(raw_entry)
            entry["codec"] = _validate_codec(
                entry.get("codec", default_codec),
                allow_experimental=allow_experimental,
                context=f"l5_manifest.json:projection_specs[{norm!r}]",
            )
            proj_specs[norm] = entry
        extra: dict[str, Any] = {
            "legacy_l5_defaults": {
                "box_bits": int(l5.box_bits),
                "dual_grid": bool(l5.dual_grid),
                "input_transform": str(l5.input_transform),
                "legacy_format_version": int(l5.format_version),
                "rht_block_size": int(l5.rht_block_size),
                "rht_seed": int(l5.rht_seed),
                "symmetric": bool(l5.symmetric),
                "use_subgain": bool(l5.use_subgain),
            }
        }
        if l5.extra_metadata:
            extra["legacy_extra_metadata"] = dict(l5.extra_metadata)
        return ShapeManifestIR(
            root=l5.root,
            format_version=SHAPE_MANIFEST_FORMAT_VERSION,
            source_kind="legacy_l5",
            kind=str(l5.kind),
            default_codec=default_codec,
            layer_files=dict(sorted(l5.layer_files.items())),
            projection_specs=proj_specs,
            extra_metadata=extra,
        )

    xort_path = root / "xort_manifest.json"
    if os.path.lexists(xort_path):
        _read_json_object_strict(root, "xort_manifest.json", allow_symlinks=allow_symlinks)
        from .xort_io import discover_xort_layer_files

        xm = discover_xort_layer_files(root, layers=layers)
        default_codec = _validate_codec(
            xm.codec, allow_experimental=allow_experimental, context="xort_manifest.json"
        )
        for li, rel in xm.layer_files.items():
            _ensure_within_root(xm.root, rel, field_name=f"layer_files[{li}]", require_safetensors=True)
        norm_codecs: dict[str, str] = {}
        for raw_stem, raw_c in sorted(xm.codecs.items()):
            norm = _normalize_shape_stem(raw_stem)
            val_c = _validate_codec(
                raw_c,
                allow_experimental=allow_experimental,
                context=f"xort_manifest.json:codecs[{raw_stem!r}]",
            )
            if norm in norm_codecs and norm_codecs[norm] != val_c:
                raise ValueError(
                    f"Conflicting normalized codec entries for {norm!r} in xort_manifest.json: "
                    f"{norm_codecs[norm]!r} vs {val_c!r}"
                )
            norm_codecs[norm] = val_c
        norm_k_dims: dict[str, int] = {}
        for raw_stem, raw_k in sorted(xm.k_dims.items()):
            norm = _normalize_shape_stem(raw_stem)
            val_k = int(raw_k)
            if norm in norm_k_dims and norm_k_dims[norm] != val_k:
                raise ValueError(
                    f"Conflicting normalized k_dim entries for {norm!r} in xort_manifest.json: "
                    f"{norm_k_dims[norm]} vs {val_k}"
                )
            norm_k_dims[norm] = val_k
        proj_specs = {}
        for norm in sorted(set(norm_codecs) | set(norm_k_dims)):
            entry = {"codec": norm_codecs.get(norm, default_codec)}
            if norm in norm_k_dims:
                entry["k_dim"] = norm_k_dims[norm]
            proj_specs[norm] = entry
        extra = {
            "legacy_xort_defaults": {
                "L": int(xm.L),
                "codecs": dict(xm.codecs),
                "k_dims": {str(k): int(v) for k, v in xm.k_dims.items()},
                "legacy_format_version": int(xm.format_version),
            }
        }
        if xm.extra_metadata:
            extra["legacy_extra_metadata"] = dict(xm.extra_metadata)
        return ShapeManifestIR(
            root=xm.root,
            format_version=SHAPE_MANIFEST_FORMAT_VERSION,
            source_kind="legacy_xort",
            kind=str(xm.kind),
            default_codec=default_codec,
            layer_files=dict(sorted(xm.layer_files.items())),
            projection_specs=proj_specs,
            extra_metadata=extra,
        )

    e8_path = root / "e8_manifest.json"
    if os.path.lexists(e8_path):
        _read_json_object_strict(root, "e8_manifest.json", allow_symlinks=allow_symlinks)
        from .e8_lattice import discover_e8_layer_files

        em = discover_e8_layer_files(root, layers=layers)
        for li, rel in em.layer_files.items():
            _ensure_within_root(em.root, rel, field_name=f"layer_files[{li}]", require_safetensors=True)
        proj_specs = {}
        for raw_stem, raw_entry in em.projection_specs.items():
            norm = _normalize_shape_stem(raw_stem)
            if norm in proj_specs:
                raise ValueError(
                    f"Duplicate normalized projection_specs key {norm!r} in e8_manifest.json"
                )
            proj_specs[norm] = {"codec": "e8", **dict(raw_entry)}
        extra = {
            "legacy_e8_defaults": {
                "act": str(em.act),
                "bits": int(em.bits),
                "compand_mode": str(em.compand_mode),
                "input_transform": str(em.input_transform),
                "symmetric": bool(em.symmetric),
            }
        }
        return ShapeManifestIR(
            root=em.root,
            format_version=SHAPE_MANIFEST_FORMAT_VERSION,
            source_kind="legacy_e8",
            kind="moe",
            default_codec="e8",
            layer_files=dict(sorted(em.layer_files.items())),
            projection_specs=proj_specs,
            extra_metadata=extra,
        )

    cfg_path = root / "config.json"
    if os.path.lexists(cfg_path):
        raw_cfg = _read_json_object_strict(root, "config.json", allow_symlinks=allow_symlinks)
        tc = raw_cfg.get("text_config")
        tc_map = tc if isinstance(tc, Mapping) else raw_cfg
        omx_raw = raw_cfg.get("omx_xort") if "omx_xort" in raw_cfg else tc_map.get("omx_xort")
        if omx_raw is not None and not (isinstance(omx_raw, Mapping) and len(omx_raw) == 0):
            from .moe_xort_mixed_metal import validate_omx_xort_metadata

            raw_nl = (
                tc_map["num_hidden_layers"]
                if "num_hidden_layers" in tc_map
                else raw_cfg.get("num_hidden_layers")
            )
            num_layers = (
                0
                if raw_nl is None
                else _validate_int_not_bool(raw_nl, "num_hidden_layers", context="config.json")
            )
            raw_ne: Any = None
            for src in (tc_map, raw_cfg):
                for key in ("num_experts", "num_local_experts"):
                    if key in src and src[key] is not None:
                        raw_ne = src[key]
                        break
                if raw_ne is not None:
                    break
            num_experts = (
                0
                if raw_ne is None
                else _validate_int_not_bool(raw_ne, "num_experts", context="config.json")
            )
            if num_layers < 0 or num_experts < 0:
                raise ValueError(
                    f"Negative num_hidden_layers/num_experts in config.json: "
                    f"{num_layers}, {num_experts}"
                )
            omx = validate_omx_xort_metadata(
                {"omx_xort": omx_raw},
                num_layers=num_layers,
                num_experts=num_experts,
            )
            assert omx is not None
            want = (
                None
                if layers is None
                else {_validate_int_not_bool(i, "layers", context="config.json") for i in layers}
            )
            perm_file = omx.get("permutation_file")
            if perm_file is not None:
                _ensure_within_root(
                    root,
                    perm_file,
                    field_name="omx_xort.permutation_file",
                    require_safetensors=False,
                )
            moe_tiers: dict[int, dict[str, Any]] = {}
            for li, n_hot in enumerate(omx["n_hot_per_layer"]):
                if want is not None and li not in want:
                    continue
                moe_tiers[li] = {
                    "cold_format": "xort_g128",
                    "hot_format": str(omx["hot_format"]),
                    "n_hot": int(n_hot),
                    "num_experts": int(num_experts),
                    "permutation_file": perm_file,
                    "xort_L": int(omx["xort_L"]),
                }
            head_spec: dict[str, Any] = {}
            bw = raw_cfg.get("bitwoven_lm_head") or tc_map.get("bitwoven_lm_head")
            if isinstance(bw, Mapping) and bw:
                for hkey in ("hi4_file", "lo4_file"):
                    if bw.get(hkey) is not None:
                        _ensure_within_root(
                            root,
                            bw[hkey],
                            field_name=f"bitwoven_lm_head.{hkey}",
                            require_safetensors=True,
                        )
                head_spec.update(dict(bw))
            if raw_cfg.get("mmap_embeddings") or tc_map.get("mmap_embeddings"):
                head_spec["mmap_embeddings"] = True
            return ShapeManifestIR(
                root=root,
                format_version=SHAPE_MANIFEST_FORMAT_VERSION,
                source_kind="legacy_omx",
                kind="mixed",
                default_codec="omx_xort_v1",
                moe_tiers=moe_tiers,
                head_spec=head_spec,
                extra_metadata={"omx_xort": dict(omx)},
            )

    raise FileNotFoundError(
        f"No {SHAPE_MANIFEST_FILENAME} or legacy manifest "
        f"(l5_manifest.json, xort_manifest.json, e8_manifest.json, config.json['omx_xort']) "
        f"found in {root}"
    )


def write_shape_manifest(
    manifest: ShapeManifestIR,
    output_dir: str | Path | None = None,
) -> Path:
    """Atomically write `manifest` as `shape_manifest.json` (`tmp` + `fsync` + `os.replace`)."""
    out_dir = Path(output_dir if output_dir is not None else manifest.root).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / SHAPE_MANIFEST_FILENAME
    tmp = out_dir / f".{SHAPE_MANIFEST_FILENAME}.{uuid.uuid4().hex}.tmp"
    payload = json.dumps(manifest.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(tmp), flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, target)
    finally:
        if os.path.lexists(tmp):
            tmp.unlink(missing_ok=True)
    return target


def _find_tensor_prefix(
    tensors: Mapping[str, Any],
    key_prefix: str,
    required_suffix: str,
) -> str:
    stem = _normalize_shape_stem(key_prefix)
    for cand in (
        key_prefix,
        stem,
        f"model.{stem}",
        f"language_model.model.{stem}",
        f"model.language_model.{stem}",
    ):
        if f"{cand}.{required_suffix}" in tensors:
            return cand
    return stem


def load_shape_projection(
    manifest: ShapeManifestIR,
    tensors: Mapping[str, Any],
    key_prefix: str,
    **kwargs: Any,
) -> Any:
    """Thin projection loader delegating to `l5_io`, `xort_io`, `e8_lattice`, or MLX `nn` linears."""
    spec = manifest.resolve_projection_spec(key_prefix)
    raw_codec = str(kwargs.pop("codec", spec.get("codec", manifest.default_codec))).strip().lower()
    codec = _CODEC_ALIASES.get(raw_codec, raw_codec)
    if codec in KILLED_CODECS:
        raise ValueError(
            f"Codec {codec!r} is killed (see dead-ends-registry.md Row 267) for {key_prefix!r}"
        )
    stem = _normalize_shape_stem(key_prefix)

    if codec in _L5_CODECS:
        from .l5_io import (
            DEFAULT_L5_BOX_BITS,
            DEFAULT_L5_RHT_BLOCK_SIZE,
            DEFAULT_L5_RHT_SEED,
            L5_D8_CODECS,
            L5LayerManifest,
            l5_d8_bpw_for_codec,
            load_l5_linear,
        )

        default_bb = l5_d8_bpw_for_codec(codec) + 1 if codec in L5_D8_CODECS else DEFAULT_L5_BOX_BITS
        entry = dict(spec)
        entry["codec"] = codec
        l5_man = L5LayerManifest(
            root=manifest.root,
            format_version=2 if codec != "l5_box_g64" else 1,
            kind=manifest.kind if manifest.kind in ("dense", "moe", "mixed") else "dense",
            box_bits=int(entry.get("box_bits", default_bb)),
            symmetric=bool(entry.get("symmetric", True)),
            use_subgain=bool(entry.get("use_subgain", True)),
            input_transform=str(entry.get("input_transform", "fwht64")),
            rht_block_size=int(entry.get("rht_block_size", DEFAULT_L5_RHT_BLOCK_SIZE)),
            rht_seed=int(entry.get("rht_seed", DEFAULT_L5_RHT_SEED)),
            projection_specs={stem: entry},
            dual_grid=False if codec in L5_D8_CODECS else bool(entry.get("dual_grid", False)),
            codec=codec,
        )
        return load_l5_linear(tensors, stem, manifest=l5_man, codec=codec, **kwargs)

    if codec in _XORT_CODECS:
        from .xort_io import (
            DEFAULT_XORT_L,
            XORT3_L,
            XortLayerManifest,
            load_xort_linear,
        )

        eff_prefix = _find_tensor_prefix(tensors, key_prefix, "packed")
        xort_def = manifest.extra_metadata.get("legacy_xort_defaults")
        xort_def_map = xort_def if isinstance(xort_def, Mapping) else {}
        default_l = XORT3_L if codec == "xort3_g128" else int(xort_def_map.get("L", DEFAULT_XORT_L))
        depth = int(kwargs.pop("L", spec.get("L", default_l)))
        k_dims = {str(k): int(v) for k, v in (xort_def_map.get("k_dims") or {}).items()}
        if "k_dim" in spec:
            k_dims[eff_prefix] = int(spec["k_dim"])
        codecs_map = {str(k): str(v) for k, v in (xort_def_map.get("codecs") or {}).items()}
        codecs_map[eff_prefix] = codec
        xm = XortLayerManifest(
            root=manifest.root,
            kind=manifest.kind if manifest.kind in ("dense", "moe", "mixed") else "dense",
            L=depth,
            k_dims=k_dims,
            codec=codec,
            codecs=codecs_map,
        )
        return load_xort_linear(tensors, eff_prefix, manifest=xm, codec=codec, **kwargs)

    if codec == "e8":
        from .e8_lattice import E8ExpertProjection

        eff_prefix = _find_tensor_prefix(tensors, key_prefix, "codes")
        if f"{eff_prefix}.codes" not in tensors:
            eff_prefix = _find_tensor_prefix(tensors, key_prefix, "cl1152_weights")
        codes = tensors.get(f"{eff_prefix}.codes")
        scales = tensors.get(f"{eff_prefix}.scales")
        cl1152 = tensors.get(f"{eff_prefix}.cl1152_weights")
        if codes is None and scales is None and cl1152 is None:
            raise ValueError(f"Missing E8 tensors for {key_prefix!r}")
        bits = int(kwargs.pop("bits", spec.get("bits", 3)))
        symmetric = bool(kwargs.pop("symmetric", spec.get("symmetric", True)))
        compand_mode = str(kwargs.pop("compand_mode", spec.get("compand_mode", "none")))
        input_transform = str(kwargs.pop("input_transform", spec.get("input_transform", "fwht64")))
        return E8ExpertProjection(
            codes,
            scales,
            bits=bits,
            symmetric=symmetric,
            compand_mode=compand_mode,
            input_transform=input_transform,
            cl1152_weights=cl1152,
            **kwargs,
        )

    if codec in ("bf16", "fp16"):
        import mlx.nn as nn

        eff_prefix = _find_tensor_prefix(tensors, key_prefix, "weight")
        w = tensors.get(f"{eff_prefix}.weight")
        if w is None:
            raise ValueError(f"Missing dense weight tensor {eff_prefix!r}.weight")
        if w.ndim != 2:
            raise ValueError(
                f"Expected 2D dense weight tensor for {eff_prefix!r}, got shape {tuple(w.shape)}"
            )
        b = tensors.get(f"{eff_prefix}.bias", kwargs.pop("fallback_bias", None))
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for {codec} linear: {sorted(kwargs)}")
        lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=(b is not None))
        lin.weight = w
        if b is not None:
            lin.bias = b
        return lin

    if codec in _STD_QUANT_SPECS:
        import mlx.nn as nn

        bits, group_size, mode = _STD_QUANT_SPECS[codec]
        eff_prefix = _find_tensor_prefix(tensors, key_prefix, "weight")
        w = tensors.get(f"{eff_prefix}.weight")
        s = tensors.get(f"{eff_prefix}.scales")
        if w is None or s is None:
            raise ValueError(f"Missing quantized tensors for {eff_prefix!r} ({codec})")
        if w.ndim != 2 or s.ndim != 2 or int(w.shape[0]) != int(s.shape[0]):
            raise ValueError(
                f"Incompatible quantized tensor shapes for {eff_prefix!r} ({codec}): "
                f"weight={tuple(w.shape)}, scales={tuple(s.shape)}"
            )
        qb = tensors.get(f"{eff_prefix}.biases")
        if mode == "affine" and qb is None:
            raise ValueError(
                f"Missing required affine biases tensor {eff_prefix!r}.biases ({codec})"
            )
        if qb is not None and (qb.ndim != 2 or tuple(qb.shape) != tuple(s.shape)):
            raise ValueError(
                f"Incompatible affine biases shape for {eff_prefix!r} ({codec}): "
                f"biases={tuple(qb.shape)}, scales={tuple(s.shape)}"
            )
        lb = tensors.get(f"{eff_prefix}.bias", kwargs.pop("fallback_bias", None))
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for {codec} linear: {sorted(kwargs)}")
        in_dims = int(s.shape[1]) * group_size
        out_dims = int(w.shape[0])
        ql = nn.QuantizedLinear(
            in_dims,
            out_dims,
            bias=(lb is not None),
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        ql.weight = w
        ql.scales = s
        if qb is not None:
            ql.biases = qb
        if lb is not None:
            ql.bias = lb
        return ql

    raise ValueError(f"Unsupported codec {codec!r} in load_shape_projection for {key_prefix!r}")


def load_shape_layer_files(
    manifest: ShapeManifestIR,
    *,
    layers: Sequence[int] | None = None,
) -> dict[int, Path]:
    """Return validated, resolved layer safetensors paths strictly inside `manifest.root`.

    For Hugging Face cache snapshots (``<repo>/snapshots/<rev>``), resolved paths live as flat
    files in the sibling non-symlink ``<repo>/blobs/`` directory and typically omit the
    ``.safetensors`` suffix; callers passing them to ``mx.load`` must pass ``format="safetensors"``.
    """
    want = (
        None
        if layers is None
        else {_validate_int_not_bool(i, "layers") for i in layers}
    )
    resolved: dict[int, Path] = {}
    for li, rel in sorted(manifest.layer_files.items()):
        if want is not None and int(li) not in want:
            continue
        fp = _ensure_within_root(
            manifest.root, rel, field_name=f"layer_files[{li}]", require_safetensors=True
        )
        if not fp.is_file():
            raise FileNotFoundError(f"Missing layer {li} safetensors file: {rel!r}")
        resolved[int(li)] = fp
    return resolved


__all__ = [
    "DECIMAL_UMA_BUCKETS_GB",
    "DEFAULT_UMA_POLICY_PCTS",
    "EXPERIMENTAL_KV_MODES_V2",
    "KILLED_CODECS",
    "SHAPE_MANIFEST_FILENAME",
    "SHAPE_MANIFEST_FORMAT_VERSION",
    "SHIPPED_V1_CODECS",
    "ShapeManifestIR",
    "VALID_GDN_MODES_V2",
    "VALID_KV_MODES_V2",
    "VALID_SHAPE_KINDS",
    "VALID_SOURCE_KINDS",
    "decimal_uma_cap_bytes",
    "discover_shape_manifest",
    "evaluate_decimal_uma_buckets",
    "load_shape_layer_files",
    "load_shape_projection",
    "write_shape_manifest",
]
