"""Zero-GPU pure-CPU structural-invariant verifier for Qwen4 checkpoints (`fs-l9sl` Part A).

Runs in `O(1)` memory (`< 1 s` per checkpoint) using `O_NOFOLLOW` safetensors header
inspection and bounded byte-offset probe reads — ZERO `mlx` import, ZERO Metal GPU usage.

Fails closed with structured diagnostic findings across four structural invariants:
  1. **MTP `hc_*` precision floor (`>= 8`-bit / `BF16` / `F16` / `F32`)** and required
     `_REQUIRED_MTP_COMPONENTS` completeness when any `mtp.*` tensors exist (blocks
     Ora/Unsloth-style `Q4_K` / low-bit MTP hyper-connection collapse and truncated MTP).
  2. **MTP weight-lineage sanity** against `base_dir` (and optional `secondary_base_dir`):
     blocks naive linear blends (`alpha * W_base + (1 - alpha) * W_secondary`, e.g., 50/50
     Swift-style blends) AND stale unmodified `mtp.*` copies when the main trunk changed
     (AtomicChat-style stale MTP, unless `allow_stale_mtp=True`).
  3. **Non-zero expected subsystem edit-mask** against `base_dir`: blocks silent dropped
     MoE / expert / attention / MTP / HC / PLE / lm_head / embed exports where every
     checked tensor in an expected-modified subsystem remained unchanged.
  4. **Exact resident-vs-CPU-mmap byte prefix-sum accounting**: partitions every tensor
     and attached sidecar into disjoint `resident_gpu_bytes` and `cpu_mmap_bytes` buckets,
     verifies exact conservation (`resident + mmap == total`), and fails closed on any
     accounting drift against declared values in `config.json`, `pack_manifest.json`,
     `provenance.json`, `model.safetensors.index.json`, or explicit caller declarations.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import time
from typing import Any

import numpy as np

from fast_shared.safetensors_stream import (
    SAFETENSORS_DTYPE_ITEMSIZE,
    SAFETENSORS_FLOAT_DTYPES,
    SAFETENSORS_NP_DTYPES,
    TensorLocation,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
)

REQUIRED_MTP_COMPONENTS: frozenset[str] = frozenset(
    "mtp." + key
    for key in (
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "fc_embedding",
        "fc_hidden",
        "hyper_connection_mixer",
        "layers.0",
    )
)
_REQUIRED_MTP_COMPONENTS = REQUIRED_MTP_COMPONENTS

DEFAULT_MIN_MTP_HC_BITS: int = 8
DEFAULT_BLEND_ALPHA_BOUNDS: tuple[float, float] = (0.15, 0.85)
DEFAULT_BLEND_REL_TOL: float = 0.05
DEFAULT_STALE_MTP_COS_THRESHOLD: float = 0.99999
DEFAULT_STALE_MTP_REL_DIFF_TOL: float = 1e-3
DEFAULT_TRUNK_CHANGE_REL_TOL: float = 1e-4
DEFAULT_MIN_EDIT_ABS_TOL: float = 0.0
DEFAULT_BYTE_TOLERANCE: int = 0
DEFAULT_MAX_PROBE_ELEMS: int = 262_144

_MAX_JSON_BYTES: int = 64 << 20
_MAX_FULL_HASH_BYTES: int = 16 << 20
_HASH_CHUNK_BYTES: int = 1 << 20
_MAX_SAMPLED_STEMS_PER_CHECK: int = 512

_LAYER_RE = re.compile(r"(?:mtp\.)?layers\.\d+\.")
_BASE_MOE_LAYER_RE = re.compile(r"^layers\.(\d+)\.mlp\.(?:switch_mlp|experts)\.")
_MOE_OVERLAY_STEM_RE = re.compile(
    r"^layers\.(\d+)\.mlp\.switch_mlp\.(?:gate_up_proj|down_proj|gate_proj|up_proj)$"
)
_GGUF_BITS_RE = re.compile(r"(?:^|[^A-Z0-9])I?Q([1-8])(?:_[A-Z0-9]+|$)", re.IGNORECASE)

_TENSOR_FIELD_SUFFIXES: tuple[str, ...] = (
    ".weight_scale_inv",
    ".rht_sign_bits",
    ".xort_packed",
    ".xort_meta",
    ".hot_weight",
    ".hot_scales",
    ".hot_biases",
    ".l5_packed",
    ".l5_scales",
    ".l5_meta",
    ".e8_codes",
    ".weight",
    ".scales",
    ".biases",
    ".packed",
    ".fused",
    ".codes",
    ".meta",
    ".bias",
)

_SUB4B_FIELD_ORDER: tuple[str, ...] = (
    "xort_packed",
    "xort_meta",
    "packed",
    "meta",
    "l5_packed",
    "l5_meta",
    "l5_scales",
    "fused",
    "e8_codes",
    "codes",
)
_SUB4B_FIELD_NAMES: frozenset[str] = frozenset(_SUB4B_FIELD_ORDER)

_OVERLAY_WEIGHT_FIELDS: frozenset[str] = _SUB4B_FIELD_NAMES | frozenset({"rht_sign_bits"})
_BITWOVEN_ALWAYS_RESIDENT_KEYS: frozenset[str] = frozenset(
    {"lm_head.r_norm_ceil_f16", "lm_head.inv_perm"}
)

_SUBSYSTEM_ALIASES: dict[str, str] = {
    "moe": "moe",
    "switch_mlp": "moe",
    "experts": "experts",
    "attn": "attn",
    "attention": "attn",
    "gdn": "gdn",
    "linear_attn": "gdn",
    "qsa": "qsa",
    "self_attn": "qsa",
    "mtp": "mtp",
    "mtp_hc": "mtp_hc",
    "hc": "hc",
    "mhc": "hc",
    "hyper_connection": "hc",
    "ple": "ple",
    "lm_head": "lm_head",
    "embed": "embed",
    "embed_tokens": "embed",
    "router": "router",
}

CANONICAL_SUBSYSTEMS: frozenset[str] = frozenset(_SUBSYSTEM_ALIASES.values())

_RESIDENT_DECL_KEYS: tuple[str, ...] = ("resident_bytes", "resident_gpu_bytes")
_MMAP_DECL_KEYS: tuple[str, ...] = ("cpu_mmap_bytes", "mmap_bytes")
_TOTAL_DECL_KEYS: tuple[str, ...] = (
    "total_weight_bytes",
    "total_accounted_bytes",
    "total_payload_bytes",
)
_ACCOUNTING_SUBDICTS: tuple[str, ...] = (
    "byte_accounting",
    "accounting",
    "memory_accounting",
    "pack_invariants",
)


# ---------------------------------------------------------------------------
# Public structured report & exception types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackInvariantViolation:
    """Single structured invariant failure emitted by :func:`verify_qwen4_pack_invariants`."""

    code: str
    invariant: str
    message: str
    tensor: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "invariant": self.invariant,
            "message": self.message,
            "tensor": self.tensor,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class MtpHcStemCheck:
    """Precision-floor audit record for a single MTP hyper-connection stem."""

    raw_stem: str
    canonical_stem: str
    dtype: str
    shape: tuple[int, ...]
    bits: float | None
    group_size: int | None
    codec: str
    min_required_bits: int
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_stem": self.raw_stem,
            "canonical_stem": self.canonical_stem,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "bits": self.bits,
            "group_size": self.group_size,
            "codec": self.codec,
            "min_required_bits": self.min_required_bits,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class MtpLineageFinding:
    """Per-tensor SHA-256, cosine similarity, and linear-blend residual lineage record."""

    canonical_stem: str
    raw_key: str
    sha256: str
    hash_scope: str
    base_sha256: str | None = None
    secondary_sha256: str | None = None
    bit_identical_to_base: bool | None = None
    cosine_vs_base: float | None = None
    rel_l2_vs_base: float | None = None
    max_abs_diff_vs_base: float | None = None
    cosine_vs_secondary: float | None = None
    blend_alpha: float | None = None
    blend_rel_residual: float | None = None
    blend_norm_residual: float | None = None
    blend_flagged: bool = False
    stale_flagged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_stem": self.canonical_stem,
            "raw_key": self.raw_key,
            "sha256": self.sha256,
            "hash_scope": self.hash_scope,
            "base_sha256": self.base_sha256,
            "secondary_sha256": self.secondary_sha256,
            "bit_identical_to_base": self.bit_identical_to_base,
            "cosine_vs_base": self.cosine_vs_base,
            "rel_l2_vs_base": self.rel_l2_vs_base,
            "max_abs_diff_vs_base": self.max_abs_diff_vs_base,
            "cosine_vs_secondary": self.cosine_vs_secondary,
            "blend_alpha": self.blend_alpha,
            "blend_rel_residual": self.blend_rel_residual,
            "blend_norm_residual": self.blend_norm_residual,
            "blend_flagged": self.blend_flagged,
            "stale_flagged": self.stale_flagged,
        }


@dataclass(frozen=True)
class SubsystemEditSummary:
    """Non-zero subsystem edit-mask verification summary against `base_dir`."""

    subsystem: str
    candidate_tensors: int
    base_tensors: int
    checked_tensors: int
    changed_tensors: int
    structural_diff_tensors: int
    max_abs_diff: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": self.subsystem,
            "candidate_tensors": self.candidate_tensors,
            "base_tensors": self.base_tensors,
            "checked_tensors": self.checked_tensors,
            "changed_tensors": self.changed_tensors,
            "structural_diff_tensors": self.structural_diff_tensors,
            "max_abs_diff": self.max_abs_diff,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class ByteAccountingSummary:
    """Exact disjoint resident-GPU vs CPU-mmap byte prefix-sum accounting receipt."""

    resident_gpu_bytes: int
    cpu_mmap_bytes: int
    total_accounted_bytes: int
    safetensors_payload_bytes: int
    sidecar_payload_bytes: int
    total_checkpoint_payload_bytes: int
    conservation_delta_bytes: int
    prefix_sum_conservation_ok: bool
    tensor_count: int
    sidecar_files: list[dict[str, Any]]
    resident_breakdown: dict[str, int]
    cpu_mmap_breakdown: dict[str, int]
    declared_checks: list[dict[str, Any]]
    mmap_embeddings: bool
    resident_lm_head: bool
    ple_resident: bool
    superseded_disk_bytes: int = 0
    index_shard_file_bytes: int = 0
    index_total_size_convention: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "resident_gpu_bytes": self.resident_gpu_bytes,
            "cpu_mmap_bytes": self.cpu_mmap_bytes,
            "superseded_disk_bytes": self.superseded_disk_bytes,
            "total_accounted_bytes": self.total_accounted_bytes,
            "safetensors_payload_bytes": self.safetensors_payload_bytes,
            "sidecar_payload_bytes": self.sidecar_payload_bytes,
            "total_checkpoint_payload_bytes": self.total_checkpoint_payload_bytes,
            "index_shard_file_bytes": self.index_shard_file_bytes,
            "index_total_size_convention": self.index_total_size_convention,
            "conservation_delta_bytes": self.conservation_delta_bytes,
            "prefix_sum_conservation_ok": self.prefix_sum_conservation_ok,
            "tensor_count": self.tensor_count,
            "sidecar_files": [dict(x) for x in self.sidecar_files],
            "resident_breakdown": dict(self.resident_breakdown),
            "cpu_mmap_breakdown": dict(self.cpu_mmap_breakdown),
            "declared_checks": [dict(x) for x in self.declared_checks],
            "mmap_embeddings": self.mmap_embeddings,
            "resident_lm_head": self.resident_lm_head,
            "ple_resident": self.ple_resident,
        }


@dataclass(frozen=True)
class PackInvariantsReport:
    """Full structured output of :func:`verify_qwen4_pack_invariants`."""

    checkpoint_dir: str
    passed: bool
    elapsed_sec: float
    has_mtp: bool
    present_mtp_components: list[str]
    missing_mtp_components: list[str]
    mtp_hc_checks: list[MtpHcStemCheck]
    mtp_lineage_findings: list[MtpLineageFinding]
    trunk_modified_vs_base: bool | None
    subsystem_edits: list[SubsystemEditSummary]
    byte_accounting: ByteAccountingSummary
    violations: list[PackInvariantViolation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_dir": self.checkpoint_dir,
            "passed": self.passed,
            "elapsed_sec": self.elapsed_sec,
            "has_mtp": self.has_mtp,
            "present_mtp_components": list(self.present_mtp_components),
            "missing_mtp_components": list(self.missing_mtp_components),
            "mtp_hc_checks": [c.to_dict() for c in self.mtp_hc_checks],
            "mtp_lineage_findings": [f.to_dict() for f in self.mtp_lineage_findings],
            "trunk_modified_vs_base": self.trunk_modified_vs_base,
            "subsystem_edits": [s.to_dict() for s in self.subsystem_edits],
            "byte_accounting": self.byte_accounting.to_dict(),
            "violations": [v.to_dict() for v in self.violations],
        }


class PackInvariantsError(ValueError):
    """Fail-closed exception carrying a structured :class:`PackInvariantsReport`."""

    def __init__(self, report: PackInvariantsReport) -> None:
        self.report = report
        self.violations = tuple(report.violations)
        lines = [
            f"Qwen4 pack invariant verification failed for {report.checkpoint_dir} "
            f"({len(report.violations)} violation(s)):"
        ]
        for v in report.violations:
            loc = f" [{v.tensor}]" if v.tensor else ""
            lines.append(f"  - {v.code}{loc}: {v.message}")
        super().__init__("\n".join(lines))


# ---------------------------------------------------------------------------
# Strict argument & safe O_NOFOLLOW filesystem helpers
# ---------------------------------------------------------------------------


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {type(val).__name__}")
    return val


def _require_int(val: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    out = int(val)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def _parse_nonneg_exact_int(val: Any) -> int | None:
    """Parse a non-negative integer or exact-precision JSON float (`< 2**53`, e.g. `113646523896.0`)."""
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (int, np.integer)):
        out = int(val)
        return out if out >= 0 else None
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if (
            math.isfinite(fval)
            and fval.is_integer()
            and fval >= 0.0
            and math.copysign(1.0, fval) > 0.0
            and fval < float(1 << 53)
        ):
            return int(fval)
        return None
    return None


def _require_finite_float(
    val: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (not NaN/inf), got {val!r}")
    if minimum is not None:
        if (strict_min and out <= minimum) or (not strict_min and out < minimum):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {minimum}, got {out}")
    if maximum is not None:
        if (strict_max and out >= maximum) or (not strict_max and out > maximum):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {maximum}, got {out}")
    return out


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is disallowed")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key {k!r}")
        out[k] = v
    return out


def _validate_rel_path(
    raw_name: Any,
    *,
    label: str,
    expected_suffix: str | None = None,
) -> str:
    if not isinstance(raw_name, str) or not raw_name or "\x00" in raw_name or "\\" in raw_name:
        raise ValueError(f"Invalid {label}: {raw_name!r}")
    p = Path(raw_name)
    if p.is_absolute() or ".." in p.parts or p.name in ("", ".", ".."):
        raise ValueError(f"Path traversal or absolute path rejected for {label}: {raw_name!r}")
    if expected_suffix is not None and (p.suffix != expected_suffix or p.name == expected_suffix):
        raise ValueError(
            f"Expected {expected_suffix!r} filename for {label}, got {raw_name!r}"
        )
    return raw_name


def _resolve_safe_child(
    root: Path,
    rel_name: str,
    *,
    allow_symlinks: bool,
    label: str,
) -> Path:
    root_res = root.expanduser().resolve()
    rel = Path(rel_name)
    cur = root_res
    for part in rel.parts:
        cur = cur / part
        if not allow_symlinks and cur.is_symlink():
            raise ValueError(f"Symlink rejected for {label}: {rel_name!r}")
    if not allow_symlinks:
        target_res = cur.resolve(strict=False)
        if os.path.commonpath([str(root_res), str(target_res)]) != str(root_res) or target_res == root_res:
            raise ValueError(f"{label} escapes checkpoint root: {rel_name!r}")
        return cur
    return cur


def _open_regular_fd(
    path: Path,
    *,
    allow_symlinks: bool,
    label: str,
) -> tuple[int, int]:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if not allow_symlinks:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing {label}: {path}") from exc
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK):
            raise ValueError(f"Symlink rejected for {label}: {path.name!r}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular file for {label}: {path.name!r}")
        return fd, int(st.st_size)
    except BaseException:
        os.close(fd)
        raise


def _open_regular_file_obj(
    path: Path,
    *,
    allow_symlinks: bool,
    label: str,
) -> Any:
    fd, _ = _open_regular_fd(path, allow_symlinks=allow_symlinks, label=label)
    try:
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _read_json_file(
    path: Path,
    *,
    allow_symlinks: bool,
    label: str,
    reject_dup_keys: bool = False,
) -> dict[str, Any]:
    fd, file_size = _open_regular_fd(path, allow_symlinks=allow_symlinks, label=label)
    if file_size > _MAX_JSON_BYTES:
        os.close(fd)
        raise ValueError(f"{label} exceeds maximum JSON size ({file_size} > {_MAX_JSON_BYTES})")
    try:
        with os.fdopen(fd, "rb") as fp:
            fd = -1
            raw = fp.read(_MAX_JSON_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError(f"{label} exceeds maximum JSON size ({_MAX_JSON_BYTES})")
    try:
        loaded = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys if reject_dup_keys else None,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Malformed JSON in {label} ({path.name}): {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {label} ({path.name})")
    return loaded


def _scan_safetensors_file_safe(
    path: Path,
    *,
    allow_symlinks: bool,
) -> tuple[dict[str, TensorLocation], dict[str, str], int]:
    """Inspect a `.safetensors` header via `O_NOFOLLOW` (`0` payload bytes read)."""
    fd, file_size = _open_regular_fd(
        path, allow_symlinks=allow_symlinks, label=f"safetensors shard {path.name!r}"
    )
    try:
        with os.fdopen(fd, "rb") as fp:
            fd = -1
            raw_len = fp.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"Truncated safetensors header length in {path.name}")
            hdr_len = int(struct.unpack("<Q", raw_len)[0])
            if hdr_len <= 0 or hdr_len > _MAX_JSON_BYTES or 8 + hdr_len > file_size:
                raise ValueError(
                    f"Invalid safetensors header length ({hdr_len}) for file size {file_size} in {path.name}"
                )
            hdr_bytes = fp.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                raise ValueError(f"Truncated safetensors JSON header in {path.name}")
    finally:
        if fd >= 0:
            os.close(fd)

    try:
        hdr = json.loads(
            hdr_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Malformed safetensors JSON header in {path.name}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"Invalid safetensors header in {path.name}: expected JSON object")

    base = 8 + hdr_len
    payload_size = file_size - base
    metadata: dict[str, str] = {}
    raw_meta = hdr.get("__metadata__")
    if raw_meta is not None:
        if not isinstance(raw_meta, Mapping):
            raise ValueError(f"Malformed __metadata__ in {path.name}")
        for mk, mv in raw_meta.items():
            metadata[str(mk)] = str(mv)

    locations: dict[str, TensorLocation] = {}
    intervals: list[tuple[int, int, str]] = []
    for key, info in hdr.items():
        if key == "__metadata__":
            continue
        if not isinstance(info, Mapping):
            raise ValueError(f"Corrupt safetensors entry for {key!r} in {path.name}")
        dt = info.get("dtype")
        if not isinstance(dt, str) or dt not in SAFETENSORS_DTYPE_ITEMSIZE:
            raise ValueError(f"Unsupported safetensors dtype {dt!r} for {key!r} in {path.name}")
        raw_shape = info.get("shape")
        if not isinstance(raw_shape, list):
            raise ValueError(f"Malformed shape for {key!r} in {path.name}")
        shape_list: list[int] = []
        for dim in raw_shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise ValueError(f"Invalid dimension {dim!r} for {key!r} in {path.name}")
            shape_list.append(dim)
        shape = tuple(shape_list)
        raw_offsets = info.get("data_offsets")
        if (
            not isinstance(raw_offsets, list)
            or len(raw_offsets) != 2
            or isinstance(raw_offsets[0], bool)
            or isinstance(raw_offsets[1], bool)
            or not isinstance(raw_offsets[0], int)
            or not isinstance(raw_offsets[1], int)
        ):
            raise ValueError(f"Malformed data_offsets for {key!r} in {path.name}")
        b0, b1 = raw_offsets[0], raw_offsets[1]
        if b0 < 0 or b1 < b0 or b1 > payload_size:
            raise ValueError(
                f"Out-of-bounds data_offsets [{b0}, {b1}] (payload_size={payload_size}) "
                f"for {key!r} in {path.name}"
            )
        expected_bytes = int(math.prod(shape)) * SAFETENSORS_DTYPE_ITEMSIZE[dt]
        if (b1 - b0) != expected_bytes:
            raise ValueError(
                f"Byte size mismatch for {key!r} in {path.name}: {b1 - b0} != {expected_bytes}"
            )
        if b1 > b0:
            intervals.append((b0, b1, key))
        locations[key] = TensorLocation(
            shard=path,
            key=key,
            dtype=dt,
            shape=shape,
            data_start=base + b0,
            data_end=base + b1,
        )

    intervals.sort(key=lambda item: (item[0], item[1]))
    for idx in range(1, len(intervals)):
        prev_lo, prev_hi, prev_k = intervals[idx - 1]
        cur_lo, cur_hi, cur_k = intervals[idx]
        if cur_lo < prev_hi:
            raise ValueError(
                f"Overlapping safetensors data_offsets in {path.name}: "
                f"{prev_k!r} [{prev_lo}, {prev_hi}] overlaps {cur_k!r} [{cur_lo}, {cur_hi}]"
            )

    return locations, metadata, int(file_size)


# ---------------------------------------------------------------------------
# Checkpoint key canonicalization, stem grouping & scanned snapshot
# ---------------------------------------------------------------------------


def _canonical_key(key: str) -> str:
    cur = key
    while cur.startswith(("language_model.", "model.")):
        cur = cur.split(".", 1)[1]
    return cur


def _split_stem_field(key: str) -> tuple[str, str]:
    for suffix in _TENSOR_FIELD_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], suffix[1:]
    return key, ""


def _is_mtp_hc_stem(canon_stem: str) -> bool:
    if not canon_stem.startswith("mtp."):
        return False
    for seg in canon_stem.split("."):
        low = seg.lower()
        if (
            "hyper_connection" in low
            or low == "hc"
            or low.startswith("hc_")
            or low.endswith("_hc")
            or "_hc_" in low
        ):
            return True
    return False


def _is_trunk_hc_key(canon: str) -> bool:
    if canon.startswith(("mtp.", "visual.", "vision_tower.", "vision_model.")):
        return False
    for seg in canon.split("."):
        low = seg.lower()
        if (
            "hyper_connection" in low
            or low == "hc"
            or low.startswith("hc_")
            or low.endswith("_hc")
            or "_hc_" in low
        ):
            return True
    return False


def _is_moe_key(canon: str) -> bool:
    if canon.startswith(("mtp.", "visual.", "vision_tower.", "vision_model.")):
        return False
    return (
        ".mlp.switch_mlp." in canon
        or ".mlp.experts." in canon
        or ".mlp.gate." in canon
        or canon.endswith(".mlp.gate")
        or ".mlp.shared_expert." in canon
        or ".mlp.shared_expert_gate." in canon
        or ".router." in canon
    )


def _is_routed_experts_key(canon: str) -> bool:
    if canon.startswith(("mtp.", "visual.", "vision_tower.", "vision_model.")):
        return False
    return ".mlp.switch_mlp." in canon or ".mlp.experts." in canon or ".experts." in canon


def _is_router_key(canon: str) -> bool:
    if canon.startswith(("mtp.", "visual.", "vision_tower.", "vision_model.")):
        return False
    return ".mlp.gate." in canon or canon.endswith(".mlp.gate") or ".router." in canon


def _is_ple_table_key(canon: str) -> bool:
    return ".ple.ple_embedding." in canon or ".ngram_embedding." in canon


def _stem_matches_subsystem(canon_stem: str, subsystem: str) -> bool:
    if subsystem == "mtp":
        return canon_stem.startswith("mtp.")
    if subsystem == "mtp_hc":
        return _is_mtp_hc_stem(canon_stem)
    if canon_stem.startswith(("mtp.", "visual.", "vision_tower.", "vision_model.")):
        return False
    if subsystem == "moe":
        return _is_moe_key(canon_stem + ".")
    if subsystem == "experts":
        return _is_routed_experts_key(canon_stem + ".")
    if subsystem == "router":
        return _is_router_key(canon_stem)
    if subsystem == "attn":
        return ".self_attn." in canon_stem or ".linear_attn." in canon_stem or ".gdn." in canon_stem
    if subsystem == "gdn":
        return ".linear_attn." in canon_stem or ".gdn." in canon_stem
    if subsystem == "qsa":
        return ".self_attn." in canon_stem
    if subsystem == "hc":
        return _is_trunk_hc_key(canon_stem)
    if subsystem == "ple":
        return ".ple." in canon_stem or "ple_embedding" in canon_stem or "ngram_embedding" in canon_stem
    if subsystem == "lm_head":
        return canon_stem == "lm_head" or canon_stem.startswith("lm_head.")
    if subsystem == "embed":
        return canon_stem == "embed_tokens" or canon_stem.startswith("embed_tokens.")
    return False


def _normalize_subsystems(raw_subsystems: Sequence[str] | None) -> tuple[str, ...]:
    if raw_subsystems is None:
        return ()
    if isinstance(raw_subsystems, (str, bytes, bytearray)):
        raise ValueError(
            "expected_modified_subsystems must be a sequence of subsystem names, not a bare string"
        )
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_subsystems:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Invalid subsystem name: {item!r}")
        norm_key = item.strip().lower()
        canon = _SUBSYSTEM_ALIASES.get(norm_key)
        if canon is None:
            raise ValueError(
                f"Unknown subsystem {item!r}; supported: {sorted(CANONICAL_SUBSYSTEMS)}"
            )
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    return tuple(out)


@dataclass
class _ScannedCheckpoint:
    root: Path
    config_raw: dict[str, Any]
    config_flat: dict[str, Any]
    locations: dict[str, TensorLocation]
    canon_to_raw: dict[str, str]
    stems: dict[str, dict[str, TensorLocation]]
    canon_to_raw_stem: dict[str, str]
    metadata: dict[str, str]
    index_total_size: int | None
    scanned_shards: set[Path]
    bitwoven_hi4: dict[str, TensorLocation]
    bitwoven_lo4: dict[str, TensorLocation]
    quant_global: dict[str, Any] = field(default_factory=dict)
    quant_overrides_by_canon: dict[str, dict[str, Any]] = field(default_factory=dict)
    index_shard_file_bytes: int = 0
    index_shard_payload_bytes: int = 0


def _index_quant_config(
    config_raw: Mapping[str, Any],
    config_flat: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Pre-index global quantization defaults and canonicalized per-stem overrides."""
    global_spec: dict[str, Any] = {}
    overrides_by_canon: dict[str, dict[str, Any]] = {}
    q_fields = ("group_size", "bits", "mode", "quant_method", "quant_type", "format")
    tables: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()
    for root in (config_raw, config_flat):
        for tk in ("quantization_config", "quantization"):
            tbl = root.get(tk)
            if isinstance(tbl, Mapping) and tbl and id(tbl) not in seen_ids:
                seen_ids.add(id(tbl))
                tables.append(tbl)
    for tbl in tables:
        for k in q_fields:
            if k in tbl and not isinstance(tbl[k], Mapping):
                global_spec[k] = tbl[k]
        for raw_k, raw_v in tbl.items():
            if not isinstance(raw_k, str) or not isinstance(raw_v, Mapping):
                continue
            ck = _canonical_key(raw_k.strip())
            if ck.endswith(".weight"):
                ck = ck[: -len(".weight")]
            if not ck:
                continue
            entry = overrides_by_canon.setdefault(ck, {})
            for k in q_fields:
                if k in raw_v:
                    entry[k] = raw_v[k]
    return global_spec, overrides_by_canon


def _scan_checkpoint_dir(
    directory: Path,
    *,
    allow_symlinks: bool,
    require_config: bool = True,
) -> _ScannedCheckpoint:
    root = directory.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {root}")

    config_raw: dict[str, Any] = {}
    config_path = root / "config.json"
    if config_path.exists() or config_path.is_symlink():
        cfg_safe = _resolve_safe_child(
            root, "config.json", allow_symlinks=allow_symlinks, label="config.json"
        )
        config_raw = _read_json_file(
            cfg_safe, allow_symlinks=allow_symlinks, label="config.json"
        )
    elif require_config:
        raise FileNotFoundError(f"Missing config.json in {root}")

    tc = config_raw.get("text_config")
    config_flat = {**config_raw, **(tc if isinstance(tc, Mapping) else {})}

    bw_cfg = config_flat.get("bitwoven_lm_head")
    bw_filenames: set[str] = set()
    if isinstance(bw_cfg, Mapping) and bw_cfg:
        for fk in ("hi4_file", "lo4_file"):
            raw_fn = bw_cfg.get(fk)
            if raw_fn is not None:
                bw_filenames.add(
                    _validate_rel_path(
                        raw_fn, label=f"bitwoven_lm_head.{fk}", expected_suffix=".safetensors"
                    )
                )

    locations: dict[str, TensorLocation] = {}
    metadata: dict[str, str] = {}
    scanned_shards: set[Path] = set()
    index_total_size: int | None = None
    index_shard_file_bytes = 0
    index_shard_payload_bytes = 0

    index_path = root / "model.safetensors.index.json"
    if index_path.exists() or index_path.is_symlink():
        idx_safe = _resolve_safe_child(
            root,
            "model.safetensors.index.json",
            allow_symlinks=allow_symlinks,
            label="model.safetensors.index.json",
        )
        idx_doc = _read_json_file(
            idx_safe,
            allow_symlinks=allow_symlinks,
            label="model.safetensors.index.json",
        )
        weight_map = idx_doc.get("weight_map")
        if not isinstance(weight_map, Mapping) or not weight_map:
            raise ValueError(f"Empty or malformed weight_map in {idx_safe.name}")
        idx_meta = idx_doc.get("metadata")
        if isinstance(idx_meta, Mapping) and "total_size" in idx_meta:
            raw_ts = idx_meta["total_size"]
            parsed_ts = _parse_nonneg_exact_int(raw_ts)
            if parsed_ts is None:
                raise ValueError(
                    f"Malformed metadata.total_size in {idx_safe.name}: {raw_ts!r}"
                )
            index_total_size = parsed_ts

        expected_by_shard: dict[str, set[str]] = defaultdict(set)
        for tk, raw_sname in weight_map.items():
            if not isinstance(tk, str) or not tk:
                raise ValueError(f"Invalid tensor key in weight_map: {tk!r}")
            sname = _validate_rel_path(
                raw_sname, label=f"weight_map[{tk!r}]", expected_suffix=".safetensors"
            )
            expected_by_shard[sname].add(tk)

        for sname in sorted(expected_by_shard):
            shard_path = _resolve_safe_child(
                root, sname, allow_symlinks=allow_symlinks, label=f"shard {sname!r}"
            )
            file_locs, file_meta, file_size = _scan_safetensors_file_safe(
                shard_path, allow_symlinks=allow_symlinks
            )
            scanned_shards.add(shard_path.resolve())
            index_shard_file_bytes += int(file_size)
            index_shard_payload_bytes += sum(int(loc.nbytes) for loc in file_locs.values())
            metadata.update(file_meta)
            expected_keys = expected_by_shard[sname]
            got_keys = set(file_locs.keys())
            missing_in_shard = sorted(expected_keys - got_keys)
            if missing_in_shard:
                raise ValueError(
                    f"Index references missing tensor(s) in {sname}: {missing_in_shard[:5]}"
                )
            extra_in_shard = sorted(got_keys - expected_keys)
            if extra_in_shard:
                raise ValueError(
                    f"Shard {sname} contains unindexed tensor(s) absent from weight_map: "
                    f"{extra_in_shard[:5]}"
                )
            for k, loc in file_locs.items():
                if k in locations:
                    raise ValueError(f"Duplicate tensor key {k!r} across shards in {root}")
                locations[k] = loc
    else:
        cand_shards = [
            p
            for p in sorted(root.iterdir())
            if p.name.endswith(".safetensors") and p.name not in bw_filenames
        ]
        if not cand_shards:
            raise FileNotFoundError(f"No .safetensors files found in {root}")
        for p in cand_shards:
            shard_path = _resolve_safe_child(
                root, p.name, allow_symlinks=allow_symlinks, label=f"shard {p.name!r}"
            )
            file_locs, file_meta, _ = _scan_safetensors_file_safe(
                shard_path, allow_symlinks=allow_symlinks
            )
            scanned_shards.add(shard_path.resolve())
            metadata.update(file_meta)
            for k, loc in file_locs.items():
                if k in locations:
                    raise ValueError(f"Duplicate tensor key {k!r} across shards in {root}")
                locations[k] = loc

    bitwoven_hi4: dict[str, TensorLocation] = {}
    bitwoven_lo4: dict[str, TensorLocation] = {}
    if isinstance(bw_cfg, Mapping) and bw_cfg:
        for fk, dst in (("hi4_file", bitwoven_hi4), ("lo4_file", bitwoven_lo4)):
            raw_fn = bw_cfg.get(fk)
            if raw_fn is None:
                continue
            fn = _validate_rel_path(
                raw_fn, label=f"bitwoven_lm_head.{fk}", expected_suffix=".safetensors"
            )
            bw_path = _resolve_safe_child(
                root, fn, allow_symlinks=allow_symlinks, label=f"bitwoven_lm_head.{fk}"
            )
            bw_res = bw_path.resolve()
            if bw_res not in scanned_shards:
                bw_locs, _, _ = _scan_safetensors_file_safe(
                    bw_path, allow_symlinks=allow_symlinks
                )
                scanned_shards.add(bw_res)
                dst.update(bw_locs)

    canon_to_raw: dict[str, str] = {}
    stems: dict[str, dict[str, TensorLocation]] = defaultdict(dict)
    canon_to_raw_stem: dict[str, str] = {}
    for raw_key, loc in locations.items():
        canon = _canonical_key(raw_key)
        if canon in canon_to_raw:
            raise ValueError(
                f"Duplicate canonical tensor key {canon!r} ({canon_to_raw[canon]!r} vs {raw_key!r})"
            )
        canon_to_raw[canon] = raw_key
        raw_stem, fld = _split_stem_field(raw_key)
        canon_stem, _ = _split_stem_field(canon)
        fld_name = fld or "weight"
        stems[canon_stem][fld_name] = loc
        canon_to_raw_stem.setdefault(canon_stem, raw_stem)

    quant_global, quant_overrides_by_canon = _index_quant_config(config_raw, config_flat)

    return _ScannedCheckpoint(
        root=root,
        config_raw=config_raw,
        config_flat=config_flat,
        locations=locations,
        canon_to_raw=canon_to_raw,
        stems=dict(stems),
        canon_to_raw_stem=canon_to_raw_stem,
        metadata=metadata,
        index_total_size=index_total_size,
        scanned_shards=scanned_shards,
        bitwoven_hi4=bitwoven_hi4,
        bitwoven_lo4=bitwoven_lo4,
        quant_global=quant_global,
        quant_overrides_by_canon=quant_overrides_by_canon,
        index_shard_file_bytes=index_shard_file_bytes,
        index_shard_payload_bytes=index_shard_payload_bytes,
    )


# ---------------------------------------------------------------------------
# Quantization spec inference & pure-NumPy streaming dequantizer (O(1) RAM)
# ---------------------------------------------------------------------------


def _lookup_quant_config(
    config_raw: Mapping[str, Any],
    config_flat: Mapping[str, Any],
    raw_stem: str,
    canon_stem: str,
    *,
    quant_global: Mapping[str, Any] | None = None,
    quant_overrides_by_canon: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(global_q_spec, per_stem_override)` merged across any key-prefix variant."""
    if quant_global is not None and quant_overrides_by_canon is not None:
        return dict(quant_global), dict(quant_overrides_by_canon.get(canon_stem, ()))
    g_spec, ov_map = _index_quant_config(config_raw, config_flat)
    return g_spec, dict(ov_map.get(canon_stem, ()))


def _parse_bits_from_quant_tag(tag: Any) -> int | None:
    if not isinstance(tag, str):
        return None
    m = _GGUF_BITS_RE.search(tag.strip())
    if m is not None:
        return int(m.group(1))
    return None


def _expected_qwen4_hc_logical_width(
    canon_stem: str,
    config_flat: Mapping[str, Any],
) -> int | None:
    hidden = config_flat.get("hidden_size", 2048)
    hc_count = config_flat.get("hc_count", 4)
    hc_lowrank = config_flat.get("hc_lowrank", 256)
    leaf = canon_stem.rsplit(".", 1)[-1]
    if leaf in ("input_mix_weight_down", "block_inject_weight"):
        if (
            isinstance(hidden, int)
            and not isinstance(hidden, bool)
            and hidden > 0
            and isinstance(hc_count, int)
            and not isinstance(hc_count, bool)
            and hc_count > 0
        ):
            return int(hidden) * int(hc_count)
    elif leaf == "input_mix_weight_up":
        if isinstance(hc_lowrank, int) and not isinstance(hc_lowrank, bool) and hc_lowrank > 0:
            return int(hc_lowrank)
    return None


def _infer_stem_precision(
    canon_stem: str,
    raw_stem: str,
    fields: Mapping[str, TensorLocation],
    config_raw: Mapping[str, Any],
    config_flat: Mapping[str, Any],
    *,
    metadata: Mapping[str, str] | None = None,
    quant_global: Mapping[str, Any] | None = None,
    quant_overrides_by_canon: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[float | None, int | None, str, str | None]:
    """Return `(bits, group_size, codec, error_reason)` using only header metadata + config."""
    global_q, ov_q = _lookup_quant_config(
        config_raw,
        config_flat,
        raw_stem,
        canon_stem,
        quant_global=quant_global,
        quant_overrides_by_canon=quant_overrides_by_canon,
    )

    for sf in _SUB4B_FIELD_ORDER:
        if sf in fields:
            if sf in ("xort_packed", "xort_meta", "packed", "meta"):
                codec, bpw = "xort", 2.25
            elif sf in ("l5_packed", "l5_meta", "l5_scales", "fused"):
                codec, bpw = "l5", 3.0
            else:
                codec, bpw = "e8", 2.0
            return bpw, None, codec, None

    w_loc = fields.get("weight") or fields.get("hot_weight")
    if w_loc is None:
        return None, None, "unknown", f"missing weight tensor for stem {raw_stem!r}"

    if "weight_scale_inv" in fields or w_loc.dtype in ("F8_E4M3", "F8_E5M2"):
        return 8.0, None, "fp8", None

    s_loc = fields.get("scales") or fields.get("hot_scales")
    b_loc = fields.get("biases") or fields.get("hot_biases")

    if s_loc is not None:
        if len(w_loc.shape) == 0 or len(s_loc.shape) == 0 or w_loc.shape[:-1] != s_loc.shape[:-1]:
            return (
                None,
                None,
                "affine",
                f"weight/scales shape mismatch ({w_loc.shape} vs {s_loc.shape})",
            )
        w_cols = int(w_loc.shape[-1])
        s_cols = int(s_loc.shape[-1])
        if w_cols <= 0 or s_cols <= 0:
            return None, None, "affine", f"non-positive quant cols ({w_cols}, {s_cols})"
        item_bits = SAFETENSORS_DTYPE_ITEMSIZE[w_loc.dtype] * 8
        total_bits_per_row = w_cols * item_bits

        # Match `_checkpoint.py:_quant_spec`: merge global defaults then per-stem override.
        eff_q: dict[str, Any] = dict(global_q)
        eff_q.update(ov_q)
        raw_eff_bits = eff_q.get("bits")
        eff_decl_bits: int | None = (
            int(raw_eff_bits)
            if (isinstance(raw_eff_bits, int) and not isinstance(raw_eff_bits, bool))
            else _parse_bits_from_quant_tag(eff_q.get("quant_type") or eff_q.get("format"))
        )
        raw_eff_gs = eff_q.get("group_size")
        eff_decl_gs: int | None = (
            int(raw_eff_gs)
            if (isinstance(raw_eff_gs, int) and not isinstance(raw_eff_gs, bool) and raw_eff_gs > 0)
            else None
        )
        logical_w = _expected_qwen4_hc_logical_width(canon_stem, config_flat)

        inferred_bits: int | None = None
        inferred_gs: int | None = None

        if logical_w is not None and logical_w % s_cols == 0 and total_bits_per_row % logical_w == 0:
            cand_gs = logical_w // s_cols
            cand_b = total_bits_per_row // logical_w
            if cand_gs in (32, 64, 128) and cand_b in (2, 3, 4, 5, 6, 8):
                inferred_bits = int(cand_b)
                inferred_gs = int(cand_gs)

        if inferred_bits is None:
            if eff_decl_gs is not None:
                k_in = s_cols * eff_decl_gs
                if k_in > 0 and total_bits_per_row % k_in == 0:
                    inferred_bits = int(total_bits_per_row // k_in)
                    inferred_gs = eff_decl_gs
                else:
                    return (
                        None,
                        eff_decl_gs,
                        "affine",
                        f"packed weight shape {w_loc.shape} incompatible with scales {s_loc.shape} and group_size={eff_decl_gs}",
                    )
            else:
                matches: list[tuple[int, int]] = []
                for cand_gs in (64, 128, 32):
                    k_in = s_cols * cand_gs
                    if total_bits_per_row % k_in == 0:
                        cand_b = total_bits_per_row // k_in
                        if cand_b in (2, 3, 4, 5, 6, 8):
                            matches.append((cand_b, cand_gs))
                if len(matches) == 1:
                    inferred_bits, inferred_gs = matches[0]
                elif len(matches) > 1:
                    min_b, min_gs = min(matches, key=lambda pair: pair[0])
                    return (
                        float(min_b),
                        int(min_gs),
                        "affine",
                        f"ambiguous undeclared group_size for {raw_stem!r} (candidates={matches})",
                    )
                else:
                    return (
                        None,
                        None,
                        "affine",
                        f"cannot infer affine bits/group_size from weight={w_loc.shape}, scales={s_loc.shape}",
                    )

        mode = str(eff_q.get("mode", "affine"))
        if mode == "affine" and b_loc is None and "hot_weight" not in fields:
            return (
                float(inferred_bits),
                inferred_gs,
                mode,
                f"missing affine biases tensor for {raw_stem!r}",
            )
        if eff_decl_bits is not None and eff_decl_bits != inferred_bits:
            eff_b = min(eff_decl_bits, inferred_bits)
            return (
                float(eff_b),
                inferred_gs,
                mode,
                f"declared quantization bits={eff_decl_bits} conflicts with header-inferred bits={inferred_bits} "
                f"(add explicit per-stem override or fix packed weights)",
            )
        if eff_decl_gs is not None and inferred_gs is not None and eff_decl_gs != inferred_gs:
            eff_b = min(eff_decl_bits, inferred_bits) if eff_decl_bits is not None else inferred_bits
            return (
                float(eff_b),
                inferred_gs,
                mode,
                f"declared quantization group_size={eff_decl_gs} conflicts with header-inferred group_size={inferred_gs}",
            )
        return float(inferred_bits), inferred_gs, mode, None

    if w_loc.dtype in SAFETENSORS_FLOAT_DTYPES:
        fbits = float(SAFETENSORS_DTYPE_ITEMSIZE[w_loc.dtype] * 8)
        return fbits, None, "float", None

    # Non-float unscaled integer weight: require explicit per-stem quant spec for U8 blobs;
    # keep plain signed I8 at 8-bit unless explicitly overridden at stem level.
    tag_bits = (
        ov_q.get("bits")
        if (isinstance(ov_q.get("bits"), int) and not isinstance(ov_q.get("bits"), bool))
        else _parse_bits_from_quant_tag(
            ov_q.get("quant_type")
            or ov_q.get("format")
            or (metadata or {}).get(f"{raw_stem}.quant_type")
            or (metadata or {}).get(f"{canon_stem}.quant_type")
        )
    )
    if tag_bits is not None:
        return float(tag_bits), None, str(ov_q.get("quant_type") or ov_q.get("mode") or "packed_int"), None
    if w_loc.dtype == "I8":
        return 8.0, None, "int8", None
    if w_loc.dtype == "U8":
        return (
            None,
            None,
            "raw_u8",
            f"unscaled raw U8 tensor {raw_stem!r} lacks weight_scale_inv or explicit per-stem quant spec",
        )
    return (
        None,
        None,
        "unknown",
        f"non-float unscaled weight dtype {w_loc.dtype!r} without scales or quant spec",
    )


def _unpack_affine_u32(packed_u32: np.ndarray, *, bits: int) -> np.ndarray:
    """Pure-NumPy MLX little-endian `uint32` affine bitstream unpacker (`bits in {2,3,4,5,6,8}`)."""
    w = np.ascontiguousarray(packed_u32, dtype=np.uint32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D packed_u32, got {w.shape}")
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if bits in (2, 4, 8):
        pf = 32 // bits
        mask = np.uint32((1 << bits) - 1)
        parts = [(w >> np.uint32(bits * k)) & mask for k in range(pf)]
        return np.stack(parts, axis=-1).reshape(rows, cols * pf)
    if bits == 3:
        if cols % 3 != 0:
            raise ValueError(f"3-bit packed cols={cols} not divisible by 3")
        tri = w.reshape(rows, cols // 3, 3)
        w0, w1, w2 = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
        out = np.zeros((rows, cols // 3, 32), dtype=np.uint32)
        for k in range(32):
            bitpos = 3 * k
            word = bitpos // 32
            sh = bitpos % 32
            cur = w0 if word == 0 else (w1 if word == 1 else w2)
            v = (cur >> np.uint32(sh)) & np.uint32(0x7)
            if sh > 29:
                nxt = w1 if word == 0 else w2
                v |= (nxt << np.uint32(32 - sh)) & np.uint32(0x7)
            out[:, :, k] = v
        return out.reshape(rows, (cols // 3) * 32)
    if bits == 5:
        if cols % 5 != 0:
            raise ValueError(f"5-bit packed cols={cols} not divisible by 5")
        blk = w.reshape(rows, cols // 5, 5)
        out = np.zeros((rows, cols // 5, 32), dtype=np.uint32)
        for k in range(32):
            bitpos = 5 * k
            word = bitpos // 32
            sh = bitpos % 32
            v = (blk[:, :, word] >> np.uint32(sh)) & np.uint32(0x1F)
            if sh > 27:
                v |= (blk[:, :, word + 1] << np.uint32(32 - sh)) & np.uint32(0x1F)
            out[:, :, k] = v
        return out.reshape(rows, (cols // 5) * 32)
    if bits == 6:
        if cols % 3 != 0:
            raise ValueError(f"6-bit packed cols={cols} not divisible by 3")
        tri = w.reshape(rows, cols // 3, 3)
        out = np.zeros((rows, cols // 3, 16), dtype=np.uint32)
        for k in range(16):
            bitpos = 6 * k
            word = bitpos // 32
            sh = bitpos % 32
            v = (tri[:, :, word] >> np.uint32(sh)) & np.uint32(0x3F)
            if sh > 26:
                v |= (tri[:, :, word + 1] << np.uint32(32 - sh)) & np.uint32(0x3F)
            out[:, :, k] = v
        return out.reshape(rows, (cols // 3) * 16)
    raise ValueError(f"Unsupported affine bitwidth for CPU dequantization: {bits}")


def _get_cached_fp(
    shard: Path,
    fp_cache: dict[Path, Any],
    stack: ExitStack,
    *,
    allow_symlinks: bool,
) -> Any:
    fp = fp_cache.get(shard)
    if fp is None:
        fp = stack.enter_context(
            _open_regular_file_obj(
                shard, allow_symlinks=allow_symlinks, label=f"shard {shard.name!r}"
            )
        )
        fp_cache[shard] = fp
    return fp


def _read_exact_slice(
    loc: TensorLocation,
    byte_offset: int,
    byte_len: int,
    fp: Any,
) -> bytes:
    if byte_offset < 0 or byte_len < 0 or byte_offset + byte_len > loc.nbytes:
        raise ValueError(
            f"Out-of-bounds read [{byte_offset}, {byte_offset + byte_len}) for {loc.key!r} (nbytes={loc.nbytes})"
        )
    if byte_len == 0:
        return b""
    fp.seek(loc.data_start + byte_offset)
    buf = fp.read(byte_len)
    if len(buf) != byte_len:
        raise ValueError(f"Truncated payload read for {loc.key!r} in {loc.shard.name}")
    return buf


def _compute_row_bands(
    n_rows: int,
    logical_cols: int,
    max_probe_elems: int,
) -> list[tuple[int, int]]:
    """Deterministic head/mid/tail row bands so float and quantized tensors sample identical rows."""
    if n_rows <= 0 or logical_cols <= 0:
        return []
    if n_rows * logical_cols <= max_probe_elems:
        return [(0, n_rows)]
    rows_per_band = max(1, (max_probe_elems // 3) // max(1, logical_cols))
    if rows_per_band * 3 >= n_rows:
        return [(0, n_rows)]
    mid_start = max(0, (n_rows // 2) - (rows_per_band // 2))
    raw_bands = [
        (0, rows_per_band),
        (mid_start, min(n_rows, mid_start + rows_per_band)),
        (max(0, n_rows - rows_per_band), n_rows),
    ]
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(raw_bands):
        if lo >= hi:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _wire_bytes_to_f32(raw: bytes, dtype: str, count: int) -> np.ndarray:
    if count == 0:
        return np.empty((0,), dtype=np.float32)
    if dtype == "BF16":
        return bf16_u16_to_f32(np.frombuffer(raw, dtype=np.dtype("<u2"), count=count))
    if dtype in ("F16", "F32", "F64"):
        return np.frombuffer(raw, dtype=SAFETENSORS_NP_DTYPES[dtype], count=count).astype(
            np.float32, copy=False
        )
    raise TypeError(f"Cannot convert non-float dtype {dtype!r} directly to float32")


def _stream_location_sha256(
    loc: TensorLocation,
    fp: Any,
    *,
    max_full_bytes: int = _MAX_FULL_HASH_BYTES,
) -> tuple[str, str]:
    """Return `(hex_sha256, hash_scope)` in bounded `O(1)` memory."""
    hasher = hashlib.sha256()
    if loc.nbytes <= max_full_bytes:
        remaining = loc.nbytes
        fp.seek(loc.data_start)
        while remaining > 0:
            chunk = fp.read(min(_HASH_CHUNK_BYTES, remaining))
            if not chunk:
                raise ValueError(f"Truncated payload hashing {loc.key!r} in {loc.shard.name}")
            hasher.update(chunk)
            remaining -= len(chunk)
        return hasher.hexdigest(), "full"

    band_bytes = max(4096, max_full_bytes // 3)
    mid_off = max(0, (loc.nbytes // 2) - (band_bytes // 2))
    tail_off = max(0, loc.nbytes - band_bytes)
    for off in (0, mid_off, tail_off):
        hasher.update(_read_exact_slice(loc, off, min(band_bytes, loc.nbytes - off), fp))
    return hasher.hexdigest(), "sampled"


def _read_float_location_probe_f32(
    loc: TensorLocation,
    fp_cache: dict[Path, Any],
    stack: ExitStack,
    *,
    allow_symlinks: bool,
    max_probe_elems: int,
) -> np.ndarray:
    """Read a deterministic bounded-RAM `float32` probe slice from a single float tensor."""
    itemsize = SAFETENSORS_DTYPE_ITEMSIZE[loc.dtype]
    fp = _get_cached_fp(loc.shard, fp_cache, stack, allow_symlinks=allow_symlinks)
    ndim = len(loc.shape)
    if ndim == 0:
        raw = _read_exact_slice(loc, 0, itemsize, fp)
        return _wire_bytes_to_f32(raw, loc.dtype, 1)
    if ndim == 1:
        n_tot = int(loc.shape[0])
        if n_tot <= max_probe_elems:
            raw = _read_exact_slice(loc, 0, n_tot * itemsize, fp)
            return _wire_bytes_to_f32(raw, loc.dtype, n_tot)
        chunk = max(1, max_probe_elems // 3)
        offs = (0, max(0, (n_tot // 2) - (chunk // 2)), max(0, n_tot - chunk))
        parts = [
            _wire_bytes_to_f32(
                _read_exact_slice(loc, off * itemsize, chunk * itemsize, fp),
                loc.dtype,
                chunk,
            )
            for off in offs
        ]
        return np.concatenate(parts, axis=0)

    n_rows = int(math.prod(loc.shape[:-1]))
    cols = int(loc.shape[-1])
    bands = _compute_row_bands(n_rows, cols, max_probe_elems)
    row_bytes = cols * itemsize
    chunks: list[np.ndarray] = []
    for r0, r1 in bands:
        cnt = (r1 - r0) * cols
        if cnt > max_probe_elems and (r1 - r0) == 1:
            cnt = max_probe_elems
        raw = _read_exact_slice(loc, r0 * row_bytes, cnt * itemsize, fp)
        chunks.append(_wire_bytes_to_f32(raw, loc.dtype, cnt))
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0,), dtype=np.float32)


def _read_stem_probe_f32(
    canon_stem: str,
    raw_stem: str,
    fields: Mapping[str, TensorLocation],
    config_raw: Mapping[str, Any],
    config_flat: Mapping[str, Any],
    fp_cache: dict[Path, Any],
    stack: ExitStack,
    *,
    allow_symlinks: bool,
    max_probe_elems: int,
    quant_global: Mapping[str, Any] | None = None,
    quant_overrides_by_canon: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[np.ndarray | None, tuple[int, ...] | None, str]:
    """Read an aligned bounded-RAM `float32` probe vector for a float or affine-quantized stem.

    Returns `(probe_1d_f32_or_None, logical_shape_or_None, format_tag)`.
    """
    w_loc = fields.get("weight")
    if w_loc is None:
        return None, None, "none"

    s_loc = fields.get("scales")
    b_loc = fields.get("biases")

    if s_loc is None and "weight_scale_inv" not in fields and w_loc.dtype in SAFETENSORS_FLOAT_DTYPES:
        vec = _read_float_location_probe_f32(
            w_loc,
            fp_cache,
            stack,
            allow_symlinks=allow_symlinks,
            max_probe_elems=max_probe_elems,
        )
        return vec, w_loc.shape, f"float_{w_loc.dtype.lower()}"

    if s_loc is not None and w_loc.dtype == "U32":
        bits_f, gs, mode, err = _infer_stem_precision(
            canon_stem,
            raw_stem,
            fields,
            config_raw,
            config_flat,
            quant_global=quant_global,
            quant_overrides_by_canon=quant_overrides_by_canon,
        )
        if err is not None or bits_f is None or gs is None:
            return None, None, "quant_unknown"
        bits = int(round(bits_f))
        if bits not in (2, 3, 4, 5, 6, 8) or s_loc.dtype not in SAFETENSORS_FLOAT_DTYPES:
            return None, None, f"quant_q{bits}"
        n_rows = int(math.prod(w_loc.shape[:-1])) if len(w_loc.shape) >= 2 else 1
        w_cols = int(w_loc.shape[-1])
        s_cols = int(s_loc.shape[-1])
        logical_cols = s_cols * gs
        logical_shape = (*w_loc.shape[:-1], logical_cols)
        bands = _compute_row_bands(n_rows, logical_cols, max_probe_elems)

        w_fp = _get_cached_fp(w_loc.shard, fp_cache, stack, allow_symlinks=allow_symlinks)
        s_fp = _get_cached_fp(s_loc.shard, fp_cache, stack, allow_symlinks=allow_symlinks)
        b_fp = (
            _get_cached_fp(b_loc.shard, fp_cache, stack, allow_symlinks=allow_symlinks)
            if b_loc is not None and b_loc.dtype in SAFETENSORS_FLOAT_DTYPES
            else None
        )
        s_item = SAFETENSORS_DTYPE_ITEMSIZE[s_loc.dtype]
        b_item = SAFETENSORS_DTYPE_ITEMSIZE[b_loc.dtype] if b_loc is not None else 0

        chunks_q: list[np.ndarray] = []
        for r0, r1 in bands:
            rc = r1 - r0
            w_raw = _read_exact_slice(w_loc, r0 * w_cols * 4, rc * w_cols * 4, w_fp)
            w_u32 = np.frombuffer(w_raw, dtype=np.dtype("<u4"), count=rc * w_cols).reshape(rc, w_cols)
            q_int = _unpack_affine_u32(w_u32, bits=bits).reshape(rc, s_cols, gs).astype(np.float32)

            s_raw = _read_exact_slice(s_loc, r0 * s_cols * s_item, rc * s_cols * s_item, s_fp)
            s_f32 = _wire_bytes_to_f32(s_raw, s_loc.dtype, rc * s_cols).reshape(rc, s_cols, 1)
            deq = q_int * s_f32
            if b_loc is not None and b_fp is not None:
                b_raw = _read_exact_slice(b_loc, r0 * s_cols * b_item, rc * s_cols * b_item, b_fp)
                b_f32 = _wire_bytes_to_f32(b_raw, b_loc.dtype, rc * s_cols).reshape(rc, s_cols, 1)
                deq = deq + b_f32
            flat_band = deq.reshape(-1)
            if rc == 1 and flat_band.size > max_probe_elems:
                flat_band = flat_band[:max_probe_elems]
            chunks_q.append(flat_band)
        vec = np.concatenate(chunks_q, axis=0) if chunks_q else np.empty((0,), dtype=np.float32)
        return vec, logical_shape, f"affine_q{bits}_g{gs}"

    return None, None, f"raw_{w_loc.dtype}"


def _sample_sorted_keys(keys: Sequence[str], limit: int) -> list[str]:
    ordered = list(keys)
    if len(ordered) <= limit:
        return ordered
    idxs = np.linspace(0, len(ordered) - 1, num=limit, dtype=np.int64)
    return [ordered[int(i)] for i in sorted(set(idxs.tolist()))]


# ---------------------------------------------------------------------------
# Overlay discovery (L5 / XORT) for Invariant 1 & Invariant 4
# ---------------------------------------------------------------------------


@dataclass
class _OverlayScanResult:
    stem_to_bpw: dict[str, float]
    file_records: list[dict[str, Any]]
    total_payload_bytes: int
    superseded_stems: set[str]
    superseded_bias_stems: set[str]
    superseded_moe_layers: set[int]
    shard_paths: set[Path]


def _scan_optional_overlay_dir(
    overlay_dir: Path,
    *,
    kind_name: str,
    manifest_filename: str,
    allow_symlinks: bool,
    already_scanned: set[Path] | None = None,
) -> _OverlayScanResult:
    """Inspect `l5_manifest.json` or `xort_manifest.json` (`O_NOFOLLOW`, `0` payload bytes)."""
    ov_root = overlay_dir.expanduser().resolve()
    if not ov_root.is_dir():
        raise FileNotFoundError(f"{kind_name} overlay directory not found: {ov_root}")
    man_safe = _resolve_safe_child(
        ov_root, manifest_filename, allow_symlinks=allow_symlinks, label=manifest_filename
    )
    man = _read_json_file(
        man_safe, allow_symlinks=allow_symlinks, label=manifest_filename, reject_dup_keys=True
    )
    codec = str(man.get("codec") or kind_name)
    default_bpw = 4.0 if "4bpw" in codec else (3.25 if "xort3" in codec else (3.0 if "3bpw" in codec else 2.25))
    layer_files = man.get("layer_files")
    if not isinstance(layer_files, Mapping):
        raise ValueError(f"Malformed layer_files in {man_safe}")

    stem_to_bpw: dict[str, float] = {}
    file_records: list[dict[str, Any]] = []
    seen_files: set[Path] = set()
    skip_bytes = set(already_scanned) if already_scanned else set()
    total_payload = 0
    superseded_stems: set[str] = set()
    superseded_bias_stems: set[str] = set()
    superseded_moe_layers: set[int] = set()
    for _, raw_fn in sorted(layer_files.items(), key=lambda kv: str(kv[0])):
        fn = _validate_rel_path(
            raw_fn, label=f"{manifest_filename}.layer_files", expected_suffix=".safetensors"
        )
        fp = _resolve_safe_child(
            ov_root, fn, allow_symlinks=allow_symlinks, label=f"{kind_name} shard {fn!r}"
        )
        fp_res = fp.resolve()
        if fp_res in seen_files:
            continue
        seen_files.add(fp_res)
        locs, _, _ = _scan_safetensors_file_safe(fp, allow_symlinks=allow_symlinks)
        if fp_res not in skip_bytes:
            shard_payload = sum(loc.nbytes for loc in locs.values())
            total_payload += shard_payload
            file_records.append(
                {
                    "kind": f"{kind_name}_overlay",
                    "path": str(fp),
                    "bytes": int(shard_payload),
                    "pool": "resident_gpu",
                    "category": "overlay",
                }
            )
        for k in locs:
            canon_stem, fld = _split_stem_field(_canonical_key(k))
            if fld == "bias":
                superseded_bias_stems.add(canon_stem)
                continue
            if fld in _OVERLAY_WEIGHT_FIELDS or fld in ("weight", ""):
                stem_to_bpw[canon_stem] = default_bpw
                superseded_stems.add(canon_stem)
                m_moe = _MOE_OVERLAY_STEM_RE.match(canon_stem)
                if m_moe is not None:
                    superseded_moe_layers.add(int(m_moe.group(1)))
    return _OverlayScanResult(
        stem_to_bpw=stem_to_bpw,
        file_records=file_records,
        total_payload_bytes=total_payload,
        superseded_stems=superseded_stems,
        superseded_bias_stems=superseded_bias_stems,
        superseded_moe_layers=superseded_moe_layers,
        shard_paths=seen_files,
    )


# ---------------------------------------------------------------------------
# Invariant 1: MTP HC Precision Floor & Required MTP Components
# ---------------------------------------------------------------------------


def _check_mtp_invariants(
    ckpt: _ScannedCheckpoint,
    *,
    min_mtp_hc_bits: int,
    require_mtp: bool,
    overlay_stem_bpw: Mapping[str, float],
    violations: list[PackInvariantViolation],
) -> tuple[bool, list[str], list[str], list[MtpHcStemCheck]]:
    present_components: set[str] = set()
    has_mtp = False
    for canon, raw_key in sorted(ckpt.canon_to_raw.items()):
        if not canon.startswith("mtp."):
            continue
        has_mtp = True
        m_lay = _LAYER_RE.match(canon)
        if m_lay is not None:
            present_components.add(m_lay[0][:-1])
        else:
            parts = canon.split(".", 2)
            if len(parts) < 3:
                violations.append(
                    PackInvariantViolation(
                        code="mtp_missing_required_component",
                        invariant="mtp_hc_precision",
                        tensor=raw_key,
                        message=f"Malformed MTP tensor key {raw_key!r}",
                        details={"canonical_key": canon},
                    )
                )
            else:
                present_components.add(f"{parts[0]}.{parts[1]}")

    present_sorted = sorted(present_components)
    missing_sorted = sorted(REQUIRED_MTP_COMPONENTS - present_components) if has_mtp else []

    if not has_mtp:
        if require_mtp:
            violations.append(
                PackInvariantViolation(
                    code="mtp_weights_missing",
                    invariant="mtp_hc_precision",
                    message=(
                        f"Checkpoint {ckpt.root.name!r} contains no mtp.* tensors "
                        "(require_mtp=True)"
                    ),
                    details={"required_components": sorted(REQUIRED_MTP_COMPONENTS)},
                )
            )
        return False, [], [], []

    if missing_sorted:
        violations.append(
            PackInvariantViolation(
                code="mtp_missing_required_component",
                invariant="mtp_hc_precision",
                message=(
                    f"Partial MTP checkpoint missing required component(s): {missing_sorted} "
                    f"(present: {present_sorted})"
                ),
                details={
                    "missing_components": missing_sorted,
                    "present_components": present_sorted,
                },
            )
        )

    hc_checks: list[MtpHcStemCheck] = []
    checked_stems: set[str] = set()
    for canon_stem in sorted(ckpt.stems):
        if not _is_mtp_hc_stem(canon_stem):
            continue
        checked_stems.add(canon_stem)
        raw_stem = ckpt.canon_to_raw_stem[canon_stem]
        fields = ckpt.stems[canon_stem]
        w_loc = (
            fields.get("weight")
            or fields.get("hot_weight")
            or fields[sorted(fields.keys())[0]]
        )

        if canon_stem in overlay_stem_bpw:
            ov_bpw = float(overlay_stem_bpw[canon_stem])
            passed = ov_bpw >= float(min_mtp_hc_bits)
            hc_checks.append(
                MtpHcStemCheck(
                    raw_stem=raw_stem,
                    canonical_stem=canon_stem,
                    dtype=w_loc.dtype,
                    shape=w_loc.shape,
                    bits=ov_bpw,
                    group_size=None,
                    codec="sub4b_overlay",
                    min_required_bits=min_mtp_hc_bits,
                    passed=passed,
                )
            )
            if not passed:
                violations.append(
                    PackInvariantViolation(
                        code="mtp_hc_precision_violation",
                        invariant="mtp_hc_precision",
                        tensor=w_loc.key,
                        message=(
                            f"MTP hyper-connection stem {raw_stem!r} overridden by sub-8-bit "
                            f"overlay ({ov_bpw:.2f} bpw < {min_mtp_hc_bits}-bit floor)"
                        ),
                        details={
                            "raw_stem": raw_stem,
                            "canonical_stem": canon_stem,
                            "bits": ov_bpw,
                            "min_required_bits": min_mtp_hc_bits,
                            "codec": "sub4b_overlay",
                        },
                    )
                )
            continue

        bits, gs, codec, err = _infer_stem_precision(
            canon_stem,
            raw_stem,
            fields,
            ckpt.config_raw,
            ckpt.config_flat,
            metadata=ckpt.metadata,
            quant_global=ckpt.quant_global,
            quant_overrides_by_canon=ckpt.quant_overrides_by_canon,
        )
        passed = (err is None) and (bits is not None) and (bits >= float(min_mtp_hc_bits))
        hc_checks.append(
            MtpHcStemCheck(
                raw_stem=raw_stem,
                canonical_stem=canon_stem,
                dtype=w_loc.dtype,
                shape=w_loc.shape,
                bits=bits,
                group_size=gs,
                codec=codec,
                min_required_bits=min_mtp_hc_bits,
                passed=passed,
            )
        )
        if not passed:
            bits_desc = f"{bits:g}-bit" if bits is not None else "unknown-bit"
            gs_desc = f"_g{gs}" if gs is not None else ""
            err_suffix = f" ({err})" if err else ""
            violations.append(
                PackInvariantViolation(
                    code="mtp_hc_precision_violation",
                    invariant="mtp_hc_precision",
                    tensor=w_loc.key,
                    message=(
                        f"MTP hyper-connection tensor {w_loc.key!r} has precision "
                        f"{bits_desc} ({codec}{gs_desc}, dtype={w_loc.dtype}, shape={list(w_loc.shape)}), "
                        f"below required >= {min_mtp_hc_bits}-bit floor{err_suffix}"
                    ),
                    details={
                        "raw_stem": raw_stem,
                        "canonical_stem": canon_stem,
                        "dtype": w_loc.dtype,
                        "shape": list(w_loc.shape),
                        "bits": bits,
                        "group_size": gs,
                        "codec": codec,
                        "min_required_bits": min_mtp_hc_bits,
                        "error": err,
                    },
                )
            )

    for ov_stem, ov_bpw in sorted(overlay_stem_bpw.items()):
        if ov_stem not in checked_stems and _is_mtp_hc_stem(ov_stem):
            passed = float(ov_bpw) >= float(min_mtp_hc_bits)
            hc_checks.append(
                MtpHcStemCheck(
                    raw_stem=ov_stem,
                    canonical_stem=ov_stem,
                    dtype="overlay",
                    shape=(),
                    bits=float(ov_bpw),
                    group_size=None,
                    codec="sub4b_overlay",
                    min_required_bits=min_mtp_hc_bits,
                    passed=passed,
                )
            )
            if not passed:
                violations.append(
                    PackInvariantViolation(
                        code="mtp_hc_precision_violation",
                        invariant="mtp_hc_precision",
                        tensor=ov_stem,
                        message=(
                            f"MTP hyper-connection stem {ov_stem!r} present in sub-8-bit "
                            f"overlay ({ov_bpw:.2f} bpw < {min_mtp_hc_bits}-bit floor)"
                        ),
                        details={
                            "canonical_stem": ov_stem,
                            "bits": float(ov_bpw),
                            "min_required_bits": min_mtp_hc_bits,
                            "codec": "sub4b_overlay",
                        },
                    )
                )

    return True, present_sorted, missing_sorted, hc_checks


# ---------------------------------------------------------------------------
# Invariant 2: MTP Weight-Lineage Sanity Against Base / Blended Checkpoints
# ---------------------------------------------------------------------------


def _cosine_and_rel_l2(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    diff = a64 - b64
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    nd = float(np.linalg.norm(diff))
    if na == 0.0 and nb == 0.0:
        return 1.0, 0.0, max_abs
    denom = na * nb
    cos = float(np.dot(a64, b64) / denom) if denom > 0.0 else 0.0
    cos = max(-1.0, min(1.0, cos))
    rel_l2 = nd / max(na, nb, 1e-12)
    return cos, float(rel_l2), max_abs


def _format_aware_trunk_tol(base_tol: float, fmt_a: str, fmt_b: str) -> float:
    if fmt_a == fmt_b:
        return base_tol
    fmts = {fmt_a, fmt_b}
    if any("q2" in f for f in fmts):
        return max(base_tol, 0.45)
    if any("q3" in f for f in fmts):
        return max(base_tol, 0.20)
    if any("q4" in f for f in fmts):
        return max(base_tol, 0.08)
    if any("q5" in f or "q6" in f for f in fmts):
        return max(base_tol, 0.035)
    if any("q8" in f for f in fmts):
        return max(base_tol, 0.015)
    if any("bf16" in f for f in fmts):
        return max(base_tol, 0.005)
    if any("f16" in f for f in fmts):
        return max(base_tol, 0.001)
    return base_tol


def _format_aware_stale_tols(
    base_rel_tol: float,
    base_cos_threshold: float,
    fmt_a: str,
    fmt_b: str,
) -> tuple[float, float]:
    if fmt_a == fmt_b:
        return base_rel_tol, base_cos_threshold
    fmts = {fmt_a, fmt_b}
    if any("q2" in f for f in fmts):
        return max(base_rel_tol, 0.45), min(base_cos_threshold, 0.88)
    if any("q3" in f for f in fmts):
        return max(base_rel_tol, 0.20), min(base_cos_threshold, 0.975)
    if any("q4" in f for f in fmts):
        return max(base_rel_tol, 0.09), min(base_cos_threshold, 0.995)
    if any("q5" in f or "q6" in f for f in fmts):
        return max(base_rel_tol, 0.035), min(base_cos_threshold, 0.9992)
    if any("q8" in f for f in fmts):
        return max(base_rel_tol, 0.015), min(base_cos_threshold, 0.99985)
    if any("bf16" in f for f in fmts):
        return max(base_rel_tol, 0.005), min(base_cos_threshold, 0.99997)
    if any("f16" in f for f in fmts):
        return max(base_rel_tol, 0.001), min(base_cos_threshold, 0.999995)
    return base_rel_tol, base_cos_threshold


def _format_quant_noise_floor(fmt: str) -> float:
    if "q2" in fmt:
        return 0.35
    if "q3" in fmt:
        return 0.16
    if "q4" in fmt:
        return 0.075
    if "q5" in fmt or "q6" in fmt:
        return 0.025
    if "q8" in fmt:
        return 0.010
    if "bf16" in fmt:
        return 0.0035
    if "f16" in fmt:
        return 0.0005
    return 1e-5


def _detect_trunk_modified(
    ckpt: _ScannedCheckpoint,
    base: _ScannedCheckpoint,
    *,
    cand_fps: dict[Path, Any],
    base_fps: dict[Path, Any],
    stack: ExitStack,
    allow_symlinks: bool,
    allow_base_symlinks: bool,
    trunk_change_rel_tol: float,
    max_probe_elems: int,
) -> bool:
    shared_trunk: list[str] = []
    for canon_stem in sorted(ckpt.stems):
        if canon_stem.startswith(("mtp.", "visual.", "vision_tower.", "vision_model.")):
            continue
        if _is_ple_table_key(canon_stem):
            continue
        if canon_stem not in base.stems:
            continue
        if "weight" not in ckpt.stems[canon_stem] or "weight" not in base.stems[canon_stem]:
            continue
        shared_trunk.append(canon_stem)

    probe_limit = min(int(max_probe_elems), 4096)
    sampled = _sample_sorted_keys(shared_trunk, _MAX_SAMPLED_STEMS_PER_CHECK)
    for canon_stem in sampled:
        c_fields = ckpt.stems[canon_stem]
        b_fields = base.stems[canon_stem]
        c_vec, c_shp, c_fmt = _read_stem_probe_f32(
            canon_stem,
            ckpt.canon_to_raw_stem[canon_stem],
            c_fields,
            ckpt.config_raw,
            ckpt.config_flat,
            cand_fps,
            stack,
            allow_symlinks=allow_symlinks,
            max_probe_elems=probe_limit,
            quant_global=ckpt.quant_global,
            quant_overrides_by_canon=ckpt.quant_overrides_by_canon,
        )
        b_vec, b_shp, b_fmt = _read_stem_probe_f32(
            canon_stem,
            base.canon_to_raw_stem[canon_stem],
            b_fields,
            base.config_raw,
            base.config_flat,
            base_fps,
            stack,
            allow_symlinks=allow_base_symlinks,
            max_probe_elems=probe_limit,
            quant_global=base.quant_global,
            quant_overrides_by_canon=base.quant_overrides_by_canon,
        )
        if c_vec is None or b_vec is None:
            # Same-format raw/FP8 trunk tensors: compare streaming payload hashes.
            if c_fmt == b_fmt and set(c_fields.keys()) == set(b_fields.keys()):
                c_w = c_fields["weight"]
                b_w = b_fields["weight"]
                if c_w.dtype == b_w.dtype and c_w.shape == b_w.shape:
                    for fld in sorted(c_fields.keys()):
                        cl = c_fields[fld]
                        bl = b_fields[fld]
                        if cl.dtype != bl.dtype or cl.shape != bl.shape:
                            return True
                        c_fp = _get_cached_fp(cl.shard, cand_fps, stack, allow_symlinks=allow_symlinks)
                        b_fp = _get_cached_fp(bl.shard, base_fps, stack, allow_symlinks=allow_base_symlinks)
                        ch, _ = _stream_location_sha256(cl, c_fp)
                        bh, _ = _stream_location_sha256(bl, b_fp)
                        if ch != bh:
                            return True
            continue
        if c_shp != b_shp or c_vec.shape != b_vec.shape or c_vec.size == 0:
            continue
        _, rel_l2, _ = _cosine_and_rel_l2(c_vec, b_vec)
        eff_tol = _format_aware_trunk_tol(trunk_change_rel_tol, c_fmt, b_fmt)
        if rel_l2 > eff_tol:
            return True
    return False


def _stems_bit_identical(
    c_fields: Mapping[str, TensorLocation],
    b_fields: Mapping[str, TensorLocation],
    c_fps: dict[Path, Any],
    b_fps: dict[Path, Any],
    stack: ExitStack,
    *,
    allow_symlinks: bool,
    allow_base_symlinks: bool,
    c_w_sha: str,
    b_w_sha: str,
    hash_scope: str,
) -> bool:
    if set(c_fields.keys()) != set(b_fields.keys()):
        return False
    for fld, c_loc in c_fields.items():
        b_loc = b_fields[fld]
        if c_loc.dtype != b_loc.dtype or c_loc.shape != b_loc.shape or c_loc.nbytes != b_loc.nbytes:
            return False
    if hash_scope != "full" or c_w_sha != b_w_sha:
        return False
    for fld, c_loc in c_fields.items():
        if fld == "weight":
            continue
        b_loc = b_fields[fld]
        c_fp = _get_cached_fp(c_loc.shard, c_fps, stack, allow_symlinks=allow_symlinks)
        b_fp = _get_cached_fp(b_loc.shard, b_fps, stack, allow_symlinks=allow_base_symlinks)
        cs, sc1 = _stream_location_sha256(c_loc, c_fp)
        bs, sc2 = _stream_location_sha256(b_loc, b_fp)
        if sc1 != "full" or sc2 != "full" or cs != bs:
            return False
    return True


def _check_mtp_lineage(
    ckpt: _ScannedCheckpoint,
    base: _ScannedCheckpoint,
    secondary: _ScannedCheckpoint | None,
    *,
    cand_fps: dict[Path, Any],
    base_fps: dict[Path, Any],
    sec_fps: dict[Path, Any],
    stack: ExitStack,
    allow_symlinks: bool,
    allow_base_symlinks: bool,
    allow_stale_mtp: bool,
    blend_alpha_bounds: tuple[float, float],
    blend_rel_tol: float,
    stale_mtp_cos_threshold: float,
    stale_mtp_rel_diff_tol: float,
    trunk_change_rel_tol: float,
    max_probe_elems: int,
    violations: list[PackInvariantViolation],
) -> tuple[bool, list[MtpLineageFinding]]:
    trunk_modified = _detect_trunk_modified(
        ckpt,
        base,
        cand_fps=cand_fps,
        base_fps=base_fps,
        stack=stack,
        allow_symlinks=allow_symlinks,
        allow_base_symlinks=allow_base_symlinks,
        trunk_change_rel_tol=trunk_change_rel_tol,
        max_probe_elems=max_probe_elems,
    )

    mtp_stems = [
        cs
        for cs in sorted(ckpt.stems)
        if cs.startswith("mtp.") and "weight" in ckpt.stems[cs]
    ]
    alpha_lo, alpha_hi = blend_alpha_bounds
    findings: list[MtpLineageFinding] = []
    compared_weight_stems: list[tuple[str, bool, int]] = []  # (raw_key, is_stale, ndim)

    for canon_stem in mtp_stems:
        c_fields = ckpt.stems[canon_stem]
        c_w_loc = c_fields["weight"]
        c_fp = _get_cached_fp(c_w_loc.shard, cand_fps, stack, allow_symlinks=allow_symlinks)
        c_sha, c_scope = _stream_location_sha256(c_w_loc, c_fp)

        b_sha: str | None = None
        s_sha: str | None = None
        bit_ident: bool | None = None
        cos_base: float | None = None
        rel_l2_base: float | None = None
        max_abs_base: float | None = None
        cos_sec: float | None = None
        blend_alpha: float | None = None
        blend_rel_res: float | None = None
        blend_norm_res: float | None = None
        blend_flagged = False
        stale_flagged = False

        c_vec: np.ndarray | None = None
        c_shp: tuple[int, ...] | None = None
        c_fmt = "none"
        a_vec: np.ndarray | None = None
        a_shp: tuple[int, ...] | None = None
        a_fmt = "none"

        if canon_stem in base.stems and "weight" in base.stems[canon_stem]:
            b_fields = base.stems[canon_stem]
            b_w_loc = b_fields["weight"]
            b_fp = _get_cached_fp(
                b_w_loc.shard, base_fps, stack, allow_symlinks=allow_base_symlinks
            )
            b_sha, b_scope = _stream_location_sha256(b_w_loc, b_fp)
            bit_ident = _stems_bit_identical(
                c_fields,
                b_fields,
                cand_fps,
                base_fps,
                stack,
                allow_symlinks=allow_symlinks,
                allow_base_symlinks=allow_base_symlinks,
                c_w_sha=c_sha,
                b_w_sha=b_sha,
                hash_scope=c_scope if c_scope == b_scope else "sampled",
            )
            c_vec, c_shp, c_fmt = _read_stem_probe_f32(
                canon_stem,
                ckpt.canon_to_raw_stem[canon_stem],
                c_fields,
                ckpt.config_raw,
                ckpt.config_flat,
                cand_fps,
                stack,
                allow_symlinks=allow_symlinks,
                max_probe_elems=max_probe_elems,
                quant_global=ckpt.quant_global,
                quant_overrides_by_canon=ckpt.quant_overrides_by_canon,
            )
            a_vec, a_shp, a_fmt = _read_stem_probe_f32(
                canon_stem,
                base.canon_to_raw_stem[canon_stem],
                b_fields,
                base.config_raw,
                base.config_flat,
                base_fps,
                stack,
                allow_symlinks=allow_base_symlinks,
                max_probe_elems=max_probe_elems,
                quant_global=base.quant_global,
                quant_overrides_by_canon=base.quant_overrides_by_canon,
            )
            if (
                c_vec is not None
                and a_vec is not None
                and c_shp == a_shp
                and c_vec.shape == a_vec.shape
                and c_vec.size > 0
            ):
                cos_base, rel_l2_base, max_abs_base = _cosine_and_rel_l2(c_vec, a_vec)
                eff_stale_rel, eff_stale_cos = _format_aware_stale_tols(
                    stale_mtp_rel_diff_tol, stale_mtp_cos_threshold, c_fmt, a_fmt
                )
                stale_flagged = bool(
                    bit_ident
                    or (
                        rel_l2_base <= eff_stale_rel
                        and cos_base >= eff_stale_cos
                    )
                )
                compared_weight_stems.append((c_w_loc.key, stale_flagged, len(c_shp or ())))
            elif bit_ident is not None:
                stale_flagged = bool(bit_ident)
                compared_weight_stems.append((c_w_loc.key, stale_flagged, len(c_w_loc.shape)))

        if (
            secondary is not None
            and canon_stem in secondary.stems
            and "weight" in secondary.stems[canon_stem]
        ):
            s_fields = secondary.stems[canon_stem]
            s_w_loc = s_fields["weight"]
            s_fp = _get_cached_fp(
                s_w_loc.shard, sec_fps, stack, allow_symlinks=allow_base_symlinks
            )
            s_sha, _ = _stream_location_sha256(s_w_loc, s_fp)
            b_vec, b_shp, b_fmt = _read_stem_probe_f32(
                canon_stem,
                secondary.canon_to_raw_stem[canon_stem],
                s_fields,
                secondary.config_raw,
                secondary.config_flat,
                sec_fps,
                stack,
                allow_symlinks=allow_base_symlinks,
                max_probe_elems=max_probe_elems,
                quant_global=secondary.quant_global,
                quant_overrides_by_canon=secondary.quant_overrides_by_canon,
            )
            if (
                c_vec is not None
                and a_vec is not None
                and b_vec is not None
                and c_shp == a_shp == b_shp
                and c_vec.shape == a_vec.shape == b_vec.shape
                and c_vec.size >= 16
            ):
                cos_sec, _, _ = _cosine_and_rel_l2(c_vec, b_vec)
                a64 = a_vec.astype(np.float64)
                b64 = b_vec.astype(np.float64)
                c64 = c_vec.astype(np.float64)
                d = a64 - b64
                r = c64 - b64
                d_norm = float(np.linalg.norm(d))
                a_norm = float(np.linalg.norm(a64))
                b_norm = float(np.linalg.norm(b64))
                c_norm = float(np.linalg.norm(c64))
                d_rel = d_norm / max(a_norm, b_norm, 1e-12)
                sigma_c = _format_quant_noise_floor(c_fmt)
                sigma_a = _format_quant_noise_floor(a_fmt)
                sigma_b = _format_quant_noise_floor(b_fmt)
                if a_fmt.startswith("affine_") or b_fmt.startswith("affine_"):
                    eff_noise = math.hypot(sigma_c, 0.5 * math.hypot(sigma_a, sigma_b))
                else:
                    eff_noise = max(sigma_c, 0.5 * math.hypot(sigma_a, sigma_b))
                snr_floor = max(1e-3, 2.5 * eff_noise) if blend_rel_tol > 0.0 else 1e-3
                if d_rel > 1e-3:
                    alpha = float(np.dot(r, d) / (d_norm * d_norm))
                    pred = b64 + alpha * d
                    res_l2 = float(np.linalg.norm(c64 - pred))
                    chord_res = res_l2 / d_norm
                    norm_res = res_l2 / max(c_norm, 1e-12)
                    blend_alpha = alpha
                    blend_rel_res = chord_res
                    blend_norm_res = norm_res

                    res_q_l2: float | None = None
                    if c_fmt == "float_bf16":
                        pred_q = bf16_u16_to_f32(
                            f32_to_bf16_u16(pred.astype(np.float32))
                        ).astype(np.float64)
                        res_q_l2 = float(np.linalg.norm(c64 - pred_q))
                    elif c_fmt == "float_f16":
                        pred_q = pred.astype(np.float16).astype(np.float64)
                        res_q_l2 = float(np.linalg.norm(c64 - pred_q))

                    exact_hit = chord_res <= blend_rel_tol and norm_res <= blend_rel_tol
                    quant_pred_hit = (
                        res_q_l2 is not None
                        and d_rel >= snr_floor
                        and (res_q_l2 / d_norm) <= blend_rel_tol
                        and (res_q_l2 / max(c_norm, 1e-12)) <= blend_rel_tol
                    )
                    noise_cap = min(
                        0.35 * d_norm,
                        math.hypot(blend_rel_tol * d_norm, eff_noise * c_norm),
                    )
                    noise_hit = (
                        blend_rel_tol > 0.0
                        and d_rel >= snr_floor
                        and res_l2 <= noise_cap
                    )
                    if alpha_lo <= alpha <= alpha_hi and (exact_hit or quant_pred_hit or noise_hit):
                        blend_flagged = True
                        eff_chord_tol = max(blend_rel_tol, noise_cap / d_norm) if noise_hit else blend_rel_tol
                        v_details: dict[str, Any] = {
                            "canonical_stem": canon_stem,
                            "alpha": alpha,
                            "blend_rel_residual": chord_res,
                            "blend_norm_residual": norm_res,
                            "blend_alpha_bounds": [alpha_lo, alpha_hi],
                            "blend_rel_tol": blend_rel_tol,
                            "effective_blend_rel_tol": eff_chord_tol,
                            "format_noise_floor": eff_noise,
                            "candidate_format": c_fmt,
                            "base_format": a_fmt,
                            "secondary_format": b_fmt,
                            "cosine_vs_base": cos_base,
                            "cosine_vs_secondary": cos_sec,
                            "sha256": c_sha,
                            "base_sha256": b_sha,
                            "secondary_sha256": s_sha,
                        }
                        if res_q_l2 is not None:
                            v_details["quantized_pred_rel_residual"] = res_q_l2 / d_norm
                        violations.append(
                            PackInvariantViolation(
                                code="mtp_blended_lineage_detected",
                                invariant="mtp_lineage",
                                tensor=c_w_loc.key,
                                message=(
                                    f"MTP tensor {c_w_loc.key!r} matches uncalibrated linear blend "
                                    f"alpha*base + (1-alpha)*secondary with alpha={alpha:.4f}, "
                                    f"blend_rel_residual={chord_res:.6g} <= {eff_chord_tol:.6g}"
                                ),
                                details=v_details,
                            )
                        )

        findings.append(
            MtpLineageFinding(
                canonical_stem=canon_stem,
                raw_key=c_w_loc.key,
                sha256=c_sha,
                hash_scope=c_scope,
                base_sha256=b_sha,
                secondary_sha256=s_sha,
                bit_identical_to_base=bit_ident,
                cosine_vs_base=cos_base,
                rel_l2_vs_base=rel_l2_base,
                max_abs_diff_vs_base=max_abs_base,
                cosine_vs_secondary=cos_sec,
                blend_alpha=blend_alpha,
                blend_rel_residual=blend_rel_res,
                blend_norm_residual=blend_norm_res,
                blend_flagged=blend_flagged,
                stale_flagged=stale_flagged,
            )
        )

    weight_2d = [item for item in compared_weight_stems if item[2] >= 2]
    eval_pool = weight_2d if weight_2d else compared_weight_stems
    if trunk_modified and eval_pool and all(item[1] for item in eval_pool) and not allow_stale_mtp:
        stale_keys = [item[0] for item in eval_pool]
        cos_vals = [f.cosine_vs_base for f in findings if f.cosine_vs_base is not None]
        rel_vals = [f.rel_l2_vs_base for f in findings if f.rel_l2_vs_base is not None]
        violations.append(
            PackInvariantViolation(
                code="mtp_stale_lineage_detected",
                invariant="mtp_lineage",
                tensor=stale_keys[0],
                message=(
                    f"Main trunk weights changed relative to base_dir, but all "
                    f"{len(eval_pool)} checked MTP weight tensor(s) remain stale/identical "
                    f"to base_dir (min_cos={min(cos_vals) if cos_vals else 1.0:.6f}, "
                    f"max_rel_l2={max(rel_vals) if rel_vals else 0.0:.6g}); "
                    "re-adapt MTP for the modified trunk or pass allow_stale_mtp=True"
                ),
                details={
                    "stale_mtp_count": len(eval_pool),
                    "sample_tensors": stale_keys[:8],
                    "min_cosine_vs_base": min(cos_vals) if cos_vals else None,
                    "max_rel_l2_vs_base": max(rel_vals) if rel_vals else None,
                    "stale_mtp_cos_threshold": stale_mtp_cos_threshold,
                    "stale_mtp_rel_diff_tol": stale_mtp_rel_diff_tol,
                },
            )
        )

    return trunk_modified, findings


# ---------------------------------------------------------------------------
# Invariant 3: Non-Zero Expected Subsystem Edit-Mask vs Base
# ---------------------------------------------------------------------------


def _check_subsystem_edit_masks(
    ckpt: _ScannedCheckpoint,
    base: _ScannedCheckpoint,
    *,
    subsystems: Sequence[str],
    cand_fps: dict[Path, Any],
    base_fps: dict[Path, Any],
    stack: ExitStack,
    allow_symlinks: bool,
    allow_base_symlinks: bool,
    min_edit_abs_tol: float,
    max_probe_elems: int,
    violations: list[PackInvariantViolation],
) -> list[SubsystemEditSummary]:
    summaries: list[SubsystemEditSummary] = []
    for sub in subsystems:
        c_stems = sorted(cs for cs in ckpt.stems if _stem_matches_subsystem(cs, sub))
        b_stems = sorted(bs for bs in base.stems if _stem_matches_subsystem(bs, sub))

        c_set = set(c_stems)
        b_set = set(b_stems)
        # Include bitwoven lm_head when checking lm_head subsystem
        if sub == "lm_head":
            if ckpt.bitwoven_hi4 or ckpt.bitwoven_lo4:
                c_set.add("lm_head.__bitwoven__")
            if base.bitwoven_hi4 or base.bitwoven_lo4:
                b_set.add("lm_head.__bitwoven__")

        if not c_set:
            summaries.append(
                SubsystemEditSummary(
                    subsystem=sub,
                    candidate_tensors=0,
                    base_tensors=len(b_set),
                    checked_tensors=0,
                    changed_tensors=0,
                    structural_diff_tensors=0,
                    max_abs_diff=0.0,
                    passed=False,
                )
            )
            violations.append(
                PackInvariantViolation(
                    code="subsystem_edit_missing",
                    invariant="subsystem_edit_mask",
                    message=(
                        f"Expected modified subsystem {sub!r} has 0 tensors in candidate checkpoint"
                    ),
                    details={"subsystem": sub, "base_tensors": len(b_set)},
                )
            )
            continue

        added_or_removed = len(c_set ^ b_set)
        structural_diffs = added_or_removed
        shared = sorted((c_set & b_set) - {"lm_head.__bitwoven__"})
        sampled = _sample_sorted_keys(shared, _MAX_SAMPLED_STEMS_PER_CHECK)

        changed_values = 0
        max_abs = 0.0
        checked = 0
        for cs in sampled:
            checked += 1
            c_fields = ckpt.stems[cs]
            b_fields = base.stems[cs]
            if set(c_fields.keys()) != set(b_fields.keys()):
                structural_diffs += 1
                continue
            sorted_flds = sorted(c_fields.keys())
            struct_diff_found = False
            for fld in sorted_flds:
                c_loc = c_fields[fld]
                b_loc = b_fields[fld]
                if c_loc.dtype != b_loc.dtype or c_loc.shape != b_loc.shape:
                    struct_diff_found = True
                    break
            if struct_diff_found:
                structural_diffs += 1
                continue

            stem_changed = False
            checked_flds: set[str] = set()
            if "weight" in c_fields:
                c_vec, c_shp, _ = _read_stem_probe_f32(
                    cs,
                    ckpt.canon_to_raw_stem[cs],
                    c_fields,
                    ckpt.config_raw,
                    ckpt.config_flat,
                    cand_fps,
                    stack,
                    allow_symlinks=allow_symlinks,
                    max_probe_elems=max_probe_elems,
                    quant_global=ckpt.quant_global,
                    quant_overrides_by_canon=ckpt.quant_overrides_by_canon,
                )
                b_vec, b_shp, _ = _read_stem_probe_f32(
                    cs,
                    base.canon_to_raw_stem[cs],
                    b_fields,
                    base.config_raw,
                    base.config_flat,
                    base_fps,
                    stack,
                    allow_symlinks=allow_base_symlinks,
                    max_probe_elems=max_probe_elems,
                    quant_global=base.quant_global,
                    quant_overrides_by_canon=base.quant_overrides_by_canon,
                )
                if (
                    c_vec is not None
                    and b_vec is not None
                    and c_shp == b_shp
                    and c_vec.shape == b_vec.shape
                    and c_vec.size > 0
                ):
                    checked_flds.add("weight")
                    if "scales" in c_fields:
                        checked_flds.add("scales")
                    if "biases" in c_fields:
                        checked_flds.add("biases")
                    diff = float(np.max(np.abs(c_vec.astype(np.float64) - b_vec.astype(np.float64))))
                    if diff > max_abs:
                        max_abs = diff
                    if diff > min_edit_abs_tol:
                        stem_changed = True

            if not stem_changed:
                for fld in sorted_flds:
                    if fld in checked_flds:
                        continue
                    c_loc = c_fields[fld]
                    b_loc = b_fields[fld]
                    if (
                        c_loc.dtype in SAFETENSORS_FLOAT_DTYPES
                        and b_loc.dtype in SAFETENSORS_FLOAT_DTYPES
                    ):
                        c_fvec = _read_float_location_probe_f32(
                            c_loc,
                            cand_fps,
                            stack,
                            allow_symlinks=allow_symlinks,
                            max_probe_elems=max_probe_elems,
                        )
                        b_fvec = _read_float_location_probe_f32(
                            b_loc,
                            base_fps,
                            stack,
                            allow_symlinks=allow_base_symlinks,
                            max_probe_elems=max_probe_elems,
                        )
                        if c_fvec.shape == b_fvec.shape and c_fvec.size > 0:
                            fdiff = float(
                                np.max(np.abs(c_fvec.astype(np.float64) - b_fvec.astype(np.float64)))
                            )
                            if fdiff > max_abs:
                                max_abs = fdiff
                            if fdiff > min_edit_abs_tol:
                                stem_changed = True
                                break
                            if (
                                min_edit_abs_tol == 0.0
                                and c_fvec.size < int(math.prod(c_loc.shape))
                            ):
                                c_fp = _get_cached_fp(
                                    c_loc.shard, cand_fps, stack, allow_symlinks=allow_symlinks
                                )
                                b_fp = _get_cached_fp(
                                    b_loc.shard, base_fps, stack, allow_symlinks=allow_base_symlinks
                                )
                                cs_h, _ = _stream_location_sha256(c_loc, c_fp)
                                bs_h, _ = _stream_location_sha256(b_loc, b_fp)
                                if cs_h != bs_h:
                                    stem_changed = True
                                    break
                            continue
                    c_fp = _get_cached_fp(
                        c_loc.shard, cand_fps, stack, allow_symlinks=allow_symlinks
                    )
                    b_fp = _get_cached_fp(
                        b_loc.shard, base_fps, stack, allow_symlinks=allow_base_symlinks
                    )
                    cs_h, _ = _stream_location_sha256(c_loc, c_fp)
                    bs_h, _ = _stream_location_sha256(b_loc, b_fp)
                    if cs_h != bs_h:
                        stem_changed = True
                        break

            if stem_changed:
                changed_values += 1

        passed = (changed_values + structural_diffs) > 0
        summaries.append(
            SubsystemEditSummary(
                subsystem=sub,
                candidate_tensors=len(c_set),
                base_tensors=len(b_set),
                checked_tensors=checked,
                changed_tensors=changed_values,
                structural_diff_tensors=structural_diffs,
                max_abs_diff=max_abs,
                passed=passed,
            )
        )
        if not passed:
            violations.append(
                PackInvariantViolation(
                    code="subsystem_edit_missing",
                    invariant="subsystem_edit_mask",
                    message=(
                        f"Expected modified subsystem {sub!r} has zero changes vs base_dir "
                        f"(checked={checked}, changed=0, max_abs_diff={max_abs:.6g} <= {min_edit_abs_tol})"
                    ),
                    details={
                        "subsystem": sub,
                        "candidate_tensors": len(c_set),
                        "base_tensors": len(b_set),
                        "checked_tensors": checked,
                        "changed_tensors": changed_values,
                        "structural_diff_tensors": structural_diffs,
                        "max_abs_diff": max_abs,
                        "min_edit_abs_tol": min_edit_abs_tol,
                    },
                )
            )
    return summaries


# ---------------------------------------------------------------------------
# Invariant 4: Exact Resident-vs-CPU-Mmap Byte Prefix-Sum Accounting
# ---------------------------------------------------------------------------


def _discover_ple_sidecars(
    ckpt: _ScannedCheckpoint,
    *,
    ple_sidecar_path: str | Path | None,
    extra_docs: Sequence[tuple[str, Mapping[str, Any]]],
    allow_symlinks: bool,
) -> list[tuple[Path, int]]:
    """Return deduplicated list of `(path, file_size_bytes)` for attached PLE sidecars."""
    seen: set[Path] = set()
    out: list[tuple[Path, int]] = []

    def _add_path(p: Path, *, label: str) -> None:
        fd, sz = _open_regular_fd(p, allow_symlinks=allow_symlinks, label=label)
        os.close(fd)
        res = p.resolve()
        if res not in seen:
            seen.add(res)
            out.append((p, sz))

    if ple_sidecar_path is not None:
        p = Path(ple_sidecar_path).expanduser()
        _add_path(p, label="ple_sidecar_path")

    for src_name, doc in extra_docs:
        for key in ("ple_sidecar", "ple_sidecar_file", "ple_sidecar_path"):
            raw = doc.get(key)
            if isinstance(raw, str) and raw.strip():
                rel = _validate_rel_path(raw.strip(), label=f"{src_name}.{key}")
                child = _resolve_safe_child(
                    ckpt.root, rel, allow_symlinks=allow_symlinks, label=f"{src_name}.{key}"
                )
                _add_path(child, label=f"{src_name}.{key}")

    # Auto-discover canonical PLE sidecar filenames in checkpoint root (excluding safetensors)
    for item in sorted(ckpt.root.iterdir()):
        if item.name.startswith(".") or item.name.endswith(".safetensors") or item.is_dir():
            continue
        is_named_ple = item.name in ("ple_sidecar.bin", "ple.bin") or item.suffix == ".ple"
        if not is_named_ple:
            continue
        child = _resolve_safe_child(
            ckpt.root, item.name, allow_symlinks=allow_symlinks, label=f"PLE sidecar {item.name!r}"
        )
        _add_path(child, label=f"PLE sidecar {item.name!r}")

    return out


def _extract_declared_accounting(
    source_name: str,
    doc: Mapping[str, Any],
) -> list[tuple[str, str, str, Any]]:
    """Return `(source, field_path, kind['resident'|'mmap'|'total'], raw_value)` entries."""
    found: list[tuple[str, str, str, Any]] = []
    container_keys = (*_ACCOUNTING_SUBDICTS, "extra", "text_config")

    def _scan_map(tbl: Mapping[str, Any], prefix: str, depth: int) -> None:
        for k in _RESIDENT_DECL_KEYS:
            if k in tbl and tbl[k] is not None:
                found.append((source_name, f"{prefix}{k}", "resident", tbl[k]))
        for k in _MMAP_DECL_KEYS:
            if k in tbl and tbl[k] is not None:
                found.append((source_name, f"{prefix}{k}", "mmap", tbl[k]))
        for k in _TOTAL_DECL_KEYS:
            if k in tbl and tbl[k] is not None:
                found.append((source_name, f"{prefix}{k}", "total", tbl[k]))
        if depth >= 3:
            return
        for subk in container_keys:
            sub = tbl.get(subk)
            if isinstance(sub, Mapping):
                _scan_map(sub, f"{prefix}{subk}.", depth + 1)

    _scan_map(doc, "", 0)
    return found


def _delta_component_hint(
    delta: int,
    resident_breakdown: Mapping[str, int],
    cpu_mmap_breakdown: Mapping[str, int],
    *,
    superseded_disk_bytes: int = 0,
) -> str | None:
    ad = abs(int(delta))
    if ad == 0:
        return None
    matches: list[str] = []
    for pool_lbl, tbl in (("resident", resident_breakdown), ("cpu_mmap", cpu_mmap_breakdown)):
        for cat, sz in tbl.items():
            if sz > 0 and sz == ad:
                matches.append(f"{pool_lbl}.{cat} ({sz} B)")
    if superseded_disk_bytes > 0 and superseded_disk_bytes == ad:
        matches.append(f"superseded_disk ({superseded_disk_bytes} B)")
    # Also check embed_tokens + lm_head sum
    emb_res = resident_breakdown.get("embed_tokens", 0)
    lm_res = resident_breakdown.get("lm_head", 0)
    if emb_res > 0 and lm_res > 0 and (emb_res + lm_res) == ad:
        matches.append(f"resident.embed_tokens+lm_head ({emb_res + lm_res} B)")
    if matches:
        return "delta matches " + ", ".join(matches)
    return None


def _is_superseded_base_tensor(
    canon_key: str,
    loc: TensorLocation,
    *,
    overlay_shard_paths: frozenset[Path],
    superseded_stems: frozenset[str],
    superseded_bias_stems: frozenset[str],
    superseded_moe_layers: frozenset[int],
) -> bool:
    if not superseded_stems and not superseded_bias_stems and not superseded_moe_layers:
        return False
    if loc.shard.resolve() in overlay_shard_paths:
        return False
    m_moe = _BASE_MOE_LAYER_RE.match(canon_key)
    if m_moe is not None and int(m_moe.group(1)) in superseded_moe_layers:
        return True
    canon_stem, fld = _split_stem_field(canon_key)
    fld_eff = fld or "weight"
    if fld_eff == "bias":
        return canon_stem in superseded_bias_stems
    if fld_eff in (
        "weight",
        "scales",
        "biases",
        "weight_scale_inv",
        "hot_weight",
        "hot_scales",
        "hot_biases",
        "xort_packed",
        "xort_meta",
    ):
        return canon_stem in superseded_stems
    return False


def _check_byte_accounting(
    ckpt: _ScannedCheckpoint,
    *,
    ple_sidecar_path: str | Path | None,
    overlay_files: list[dict[str, Any]],
    overlay_payload_bytes: int,
    overlay_shard_paths: frozenset[Path] = frozenset(),
    overlay_superseded_stems: frozenset[str] = frozenset(),
    overlay_superseded_bias_stems: frozenset[str] = frozenset(),
    overlay_superseded_moe_layers: frozenset[int] = frozenset(),
    mmap_embeddings: bool | None,
    resident_lm_head: bool | None,
    ple_resident: bool,
    declared_resident_bytes: int | None,
    declared_mmap_bytes: int | None,
    declared_total_bytes: int | None,
    byte_tolerance: int,
    allow_symlinks: bool,
    violations: list[PackInvariantViolation],
) -> ByteAccountingSummary:
    cfg = ckpt.config_flat
    bw_cfg = cfg.get("bitwoven_lm_head")
    has_bitwoven = isinstance(bw_cfg, Mapping) and bool(bw_cfg)
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))

    eff_mmap_embeddings = (
        bool(mmap_embeddings)
        if mmap_embeddings is not None
        else bool(cfg.get("mmap_embeddings", False))
    )
    if resident_lm_head is not None:
        eff_resident_lm_head = bool(resident_lm_head)
    elif cfg.get("cold_head_resident") is not None:
        eff_resident_lm_head = bool(cfg["cold_head_resident"])
    elif has_bitwoven:
        eff_resident_lm_head = False
    else:
        eff_resident_lm_head = True

    has_lm_head_in_index = any(
        canon == "lm_head" or canon.startswith("lm_head.") for canon in ckpt.canon_to_raw
    )
    tied_supplies_resident_head = bool(
        eff_mmap_embeddings
        and tie_word_embeddings
        and eff_resident_lm_head
        and not has_lm_head_in_index
    )

    resident_breakdown: dict[str, int] = {
        "trunk": 0,
        "hc": 0,
        "moe": 0,
        "mtp": 0,
        "embed_tokens": 0,
        "lm_head": 0,
        "ple_resident": 0,
        "vision": 0,
        "overlay": 0,
        "other": 0,
    }
    cpu_mmap_breakdown: dict[str, int] = {
        "ple_tensors": 0,
        "ple_sidecar": 0,
        "embed_tokens": 0,
        "lm_head": 0,
    }

    safetensors_payload_bytes = 0
    assigned_tensor_count = 0
    superseded_disk_bytes = 0

    for raw_key, loc in ckpt.locations.items():
        nb = int(loc.nbytes)
        safetensors_payload_bytes += nb
        assigned_tensor_count += 1
        canon = _canonical_key(raw_key)

        if _is_superseded_base_tensor(
            canon,
            loc,
            overlay_shard_paths=overlay_shard_paths,
            superseded_stems=overlay_superseded_stems,
            superseded_bias_stems=overlay_superseded_bias_stems,
            superseded_moe_layers=overlay_superseded_moe_layers,
        ):
            superseded_disk_bytes += nb
            continue

        if _is_ple_table_key(canon):
            if ple_resident:
                resident_breakdown["ple_resident"] += nb
            else:
                cpu_mmap_breakdown["ple_tensors"] += nb
        elif canon.startswith("mtp."):
            resident_breakdown["mtp"] += nb
        elif canon.startswith(("visual.", "vision_tower.", "vision_model.")):
            resident_breakdown["vision"] += nb
        elif canon == "embed_tokens" or canon.startswith("embed_tokens."):
            if eff_mmap_embeddings and not tied_supplies_resident_head:
                cpu_mmap_breakdown["embed_tokens"] += nb
            else:
                resident_breakdown["embed_tokens"] += nb
        elif canon == "lm_head" or canon.startswith("lm_head."):
            if eff_resident_lm_head:
                resident_breakdown["lm_head"] += nb
            else:
                cpu_mmap_breakdown["lm_head"] += nb
        elif _is_trunk_hc_key(canon):
            resident_breakdown["hc"] += nb
        elif _is_moe_key(canon):
            resident_breakdown["moe"] += nb
        elif canon.startswith(("layers.", "norm.", "final_norm.")):
            resident_breakdown["trunk"] += nb
        else:
            resident_breakdown["other"] += nb

    # Bitwoven lm_head_{hi4,lo4}.safetensors (when not already in locations).
    # `lm_head.r_norm_ceil_f16` and `lm_head.inv_perm` stay wired resident even in
    # pure-SSD (`hi4_resident=False`) mode, matching `BitWovenQ8ColdLMHead`.
    if ckpt.bitwoven_hi4 or ckpt.bitwoven_lo4:
        hi4_res = (
            bool(bw_cfg.get("hi4_resident", not tie_word_embeddings))
            if isinstance(bw_cfg, Mapping)
            else (not tie_word_embeddings)
        )
        for raw_k, loc in ckpt.bitwoven_hi4.items():
            nb = int(loc.nbytes)
            safetensors_payload_bytes += nb
            assigned_tensor_count += 1
            if hi4_res or _canonical_key(raw_k) in _BITWOVEN_ALWAYS_RESIDENT_KEYS:
                resident_breakdown["lm_head"] += nb
            else:
                cpu_mmap_breakdown["lm_head"] += nb
        for loc in ckpt.bitwoven_lo4.values():
            nb = int(loc.nbytes)
            safetensors_payload_bytes += nb
            assigned_tensor_count += 1
            cpu_mmap_breakdown["lm_head"] += nb

    # Load optional manifest / provenance JSON files for sidecar refs & declared bytes
    extra_docs: list[tuple[str, dict[str, Any]]] = [("config.json", ckpt.config_raw)]
    for fname in ("pack_manifest.json", "provenance.json"):
        fp = ckpt.root / fname
        if fp.exists() or fp.is_symlink():
            safe_fp = _resolve_safe_child(
                ckpt.root, fname, allow_symlinks=allow_symlinks, label=fname
            )
            extra_docs.append(
                (fname, _read_json_file(safe_fp, allow_symlinks=allow_symlinks, label=fname))
            )

    ple_sidecars = _discover_ple_sidecars(
        ckpt,
        ple_sidecar_path=ple_sidecar_path,
        extra_docs=extra_docs,
        allow_symlinks=allow_symlinks,
    )
    sidecar_files: list[dict[str, Any]] = list(overlay_files)
    sidecar_payload_bytes = int(overlay_payload_bytes)
    resident_breakdown["overlay"] += int(overlay_payload_bytes)

    for spath, sbytes in ple_sidecars:
        sidecar_payload_bytes += int(sbytes)
        if ple_resident:
            resident_breakdown["ple_resident"] += int(sbytes)
            pool_name = "resident_gpu"
            cat_name = "ple_resident"
        else:
            cpu_mmap_breakdown["ple_sidecar"] += int(sbytes)
            pool_name = "cpu_mmap"
            cat_name = "ple_sidecar"
        sidecar_files.append(
            {
                "kind": "ple_sidecar",
                "path": str(spath),
                "bytes": int(sbytes),
                "pool": pool_name,
                "category": cat_name,
            }
        )

    resident_gpu_bytes = sum(resident_breakdown.values())
    cpu_mmap_bytes = sum(cpu_mmap_breakdown.values())
    active_payload_bytes = resident_gpu_bytes + cpu_mmap_bytes
    total_accounted_bytes = active_payload_bytes + superseded_disk_bytes
    total_checkpoint_payload_bytes = safetensors_payload_bytes + sidecar_payload_bytes
    conservation_delta = total_accounted_bytes - total_checkpoint_payload_bytes
    conservation_ok = conservation_delta == 0

    if not conservation_ok:
        violations.append(
            PackInvariantViolation(
                code="byte_accounting_mismatch",
                invariant="byte_accounting",
                message=(
                    f"Exact partition conservation violated: resident({resident_gpu_bytes}) + "
                    f"mmap({cpu_mmap_bytes}) + superseded({superseded_disk_bytes}) = "
                    f"{total_accounted_bytes} != "
                    f"total_checkpoint_payload_bytes({total_checkpoint_payload_bytes}), "
                    f"delta={conservation_delta}"
                ),
                details={
                    "source": "partition_conservation",
                    "resident_gpu_bytes": resident_gpu_bytes,
                    "cpu_mmap_bytes": cpu_mmap_bytes,
                    "superseded_disk_bytes": superseded_disk_bytes,
                    "total_accounted_bytes": total_accounted_bytes,
                    "total_checkpoint_payload_bytes": total_checkpoint_payload_bytes,
                    "delta_bytes": conservation_delta,
                },
            )
        )

    declared_checks: list[dict[str, Any]] = []
    actual_by_kind = {
        "resident": resident_gpu_bytes,
        "mmap": cpu_mmap_bytes,
        "total": total_checkpoint_payload_bytes,
    }

    def _check_one_decl(
        source: str,
        field_name: str,
        kind: str,
        raw_val: Any,
        *,
        actual_override: int | None = None,
    ) -> int | None:
        actual = actual_by_kind[kind] if actual_override is None else int(actual_override)
        if isinstance(raw_val, (bool, np.bool_)) or not isinstance(raw_val, (int, np.integer)):
            declared_checks.append(
                {
                    "source": source,
                    "field": field_name,
                    "declared_bytes": raw_val,
                    "actual_bytes": actual,
                    "delta_bytes": None,
                    "passed": False,
                }
            )
            violations.append(
                PackInvariantViolation(
                    code="byte_accounting_mismatch",
                    invariant="byte_accounting",
                    message=(
                        f"Malformed declared {field_name!r} in {source}: expected non-negative int, "
                        f"got {raw_val!r}"
                    ),
                    details={"source": source, "field": field_name, "declared_bytes": raw_val},
                )
            )
            return None
        decl = int(raw_val)
        delta = actual - decl
        ok = (decl >= 0) and (abs(delta) <= byte_tolerance)
        hint = (
            None
            if ok
            else _delta_component_hint(
                delta,
                resident_breakdown,
                cpu_mmap_breakdown,
                superseded_disk_bytes=superseded_disk_bytes,
            )
        )
        rec: dict[str, Any] = {
            "source": source,
            "field": field_name,
            "declared_bytes": decl,
            "actual_bytes": actual,
            "delta_bytes": delta,
            "tolerance_bytes": byte_tolerance,
            "passed": ok,
        }
        if hint is not None:
            rec["hint"] = hint
        declared_checks.append(rec)
        if not ok:
            hint_str = f" ({hint})" if hint else ""
            violations.append(
                PackInvariantViolation(
                    code="byte_accounting_mismatch",
                    invariant="byte_accounting",
                    message=(
                        f"Byte accounting drift for {source}:{field_name}: "
                        f"declared={decl} B vs actual={actual} B "
                        f"(delta={delta:+d} B, tol={byte_tolerance} B){hint_str}"
                    ),
                    details=rec,
                )
            )
        return decl

    # 1. Explicit caller declarations
    exp_res_decl: int | None = None
    exp_mmap_decl: int | None = None
    if declared_resident_bytes is not None:
        exp_res_decl = _check_one_decl(
            "explicit", "declared_resident_bytes", "resident", declared_resident_bytes
        )
    if declared_mmap_bytes is not None:
        exp_mmap_decl = _check_one_decl(
            "explicit", "declared_mmap_bytes", "mmap", declared_mmap_bytes
        )
    if declared_total_bytes is not None:
        _check_one_decl("explicit", "declared_total_bytes", "total", declared_total_bytes)
    if exp_res_decl is not None and exp_mmap_decl is not None:
        sum_decl = exp_res_decl + exp_mmap_decl
        delta_sum = active_payload_bytes - sum_decl
        if abs(delta_sum) > byte_tolerance:
            hint = _delta_component_hint(
                delta_sum,
                resident_breakdown,
                cpu_mmap_breakdown,
                superseded_disk_bytes=superseded_disk_bytes,
            )
            hint_str = f" ({hint})" if hint else ""
            violations.append(
                PackInvariantViolation(
                    code="byte_accounting_mismatch",
                    invariant="byte_accounting",
                    message=(
                        f"Declared explicit resident({exp_res_decl}) + mmap({exp_mmap_decl}) = "
                        f"{sum_decl} B != active_payload_bytes({active_payload_bytes} B) "
                        f"(delta={delta_sum:+d} B){hint_str}"
                    ),
                    details={
                        "source": "explicit",
                        "field": "declared_resident_bytes+declared_mmap_bytes",
                        "declared_bytes": sum_decl,
                        "actual_bytes": active_payload_bytes,
                        "delta_bytes": delta_sum,
                        "hint": hint,
                    },
                )
            )

    # 2. config.json / pack_manifest.json / provenance.json declarations
    for src_name, doc in extra_docs:
        entries = _extract_declared_accounting(src_name, doc)
        seen_pair: dict[str, int] = {}
        for src, fld_path, kind, raw_val in entries:
            val_i = _check_one_decl(src, fld_path, kind, raw_val)
            if val_i is not None and kind in ("resident", "mmap") and kind not in seen_pair:
                seen_pair[kind] = val_i
        if "resident" in seen_pair and "mmap" in seen_pair:
            sum_d = seen_pair["resident"] + seen_pair["mmap"]
            delta_d = active_payload_bytes - sum_d
            if abs(delta_d) > byte_tolerance:
                hint = _delta_component_hint(
                    delta_d,
                    resident_breakdown,
                    cpu_mmap_breakdown,
                    superseded_disk_bytes=superseded_disk_bytes,
                )
                hint_str = f" ({hint})" if hint else ""
                violations.append(
                    PackInvariantViolation(
                        code="byte_accounting_mismatch",
                        invariant="byte_accounting",
                        message=(
                            f"Declared {src_name} resident({seen_pair['resident']}) + "
                            f"mmap({seen_pair['mmap']}) = {sum_d} B != "
                            f"active_payload_bytes({active_payload_bytes} B) "
                            f"(delta={delta_d:+d} B){hint_str}"
                        ),
                        details={
                            "source": src_name,
                            "field": "resident+mmap",
                            "declared_bytes": sum_d,
                            "actual_bytes": active_payload_bytes,
                            "delta_bytes": delta_d,
                            "hint": hint,
                        },
                    )
                )

    # 3. model.safetensors.index.json metadata.total_size (when > 0)
    # Accept EITHER exact HF Transformers tensor-payload sum (`index_shard_payload_bytes`)
    # OR exact mlx-lm shard file-size sum (`index_shard_file_bytes`) within `byte_tolerance`.
    index_total_size_convention: str | None = None
    if ckpt.index_total_size is not None and ckpt.index_total_size > 0:
        decl_ts = int(ckpt.index_total_size)
        indexed_payload = int(ckpt.index_shard_payload_bytes)
        indexed_files = int(ckpt.index_shard_file_bytes)
        delta_payload = indexed_payload - decl_ts
        delta_file = indexed_files - decl_ts
        ok_payload = abs(delta_payload) <= byte_tolerance
        ok_file = abs(delta_file) <= byte_tolerance

        if ok_payload and (not ok_file or abs(delta_payload) <= abs(delta_file)):
            ok_ts = True
            index_total_size_convention = "payload_bytes"
            actual_ts = indexed_payload
            delta_ts = delta_payload
        elif ok_file:
            ok_ts = True
            index_total_size_convention = "shard_file_bytes"
            actual_ts = indexed_files
            delta_ts = delta_file
        else:
            ok_ts = False
            if abs(delta_payload) <= abs(delta_file):
                actual_ts = indexed_payload
                delta_ts = delta_payload
            else:
                actual_ts = indexed_files
                delta_ts = delta_file

        hint_ts = None
        if not ok_ts:
            for cand_delta in (delta_ts, delta_payload, delta_file):
                hint_ts = _delta_component_hint(
                    cand_delta,
                    resident_breakdown,
                    cpu_mmap_breakdown,
                    superseded_disk_bytes=superseded_disk_bytes,
                )
                if hint_ts is not None:
                    break

        rec_ts: dict[str, Any] = {
            "source": "model.safetensors.index.json",
            "field": "metadata.total_size",
            "declared_bytes": decl_ts,
            "actual_bytes": actual_ts,
            "actual_payload_bytes": indexed_payload,
            "actual_shard_file_bytes": indexed_files,
            "delta_bytes": delta_ts,
            "delta_payload_bytes": delta_payload,
            "delta_shard_file_bytes": delta_file,
            "tolerance_bytes": byte_tolerance,
            "convention": index_total_size_convention,
            "passed": ok_ts,
        }
        if hint_ts is not None:
            rec_ts["hint"] = hint_ts
        declared_checks.append(rec_ts)
        if not ok_ts:
            hint_str = f" ({hint_ts})" if hint_ts else ""
            violations.append(
                PackInvariantViolation(
                    code="byte_accounting_mismatch",
                    invariant="byte_accounting",
                    message=(
                        "Byte accounting drift for model.safetensors.index.json:metadata.total_size: "
                        f"declared={decl_ts} B vs payload={indexed_payload} B "
                        f"(delta={delta_payload:+d} B) or shard_files={indexed_files} B "
                        f"(delta={delta_file:+d} B), tol={byte_tolerance} B{hint_str}"
                    ),
                    details=rec_ts,
                )
            )

    return ByteAccountingSummary(
        resident_gpu_bytes=resident_gpu_bytes,
        cpu_mmap_bytes=cpu_mmap_bytes,
        superseded_disk_bytes=superseded_disk_bytes,
        total_accounted_bytes=total_accounted_bytes,
        safetensors_payload_bytes=safetensors_payload_bytes,
        sidecar_payload_bytes=sidecar_payload_bytes,
        total_checkpoint_payload_bytes=total_checkpoint_payload_bytes,
        index_shard_file_bytes=int(ckpt.index_shard_file_bytes),
        index_total_size_convention=index_total_size_convention,
        conservation_delta_bytes=conservation_delta,
        prefix_sum_conservation_ok=conservation_ok,
        tensor_count=assigned_tensor_count,
        sidecar_files=sidecar_files,
        resident_breakdown=resident_breakdown,
        cpu_mmap_breakdown=cpu_mmap_breakdown,
        declared_checks=declared_checks,
        mmap_embeddings=eff_mmap_embeddings,
        resident_lm_head=eff_resident_lm_head,
        ple_resident=bool(ple_resident),
    )


# ---------------------------------------------------------------------------
# Main Public Entrypoint
# ---------------------------------------------------------------------------


def verify_qwen4_pack_invariants(
    checkpoint_dir: str | Path,
    *,
    min_mtp_hc_bits: int = DEFAULT_MIN_MTP_HC_BITS,
    require_mtp: bool = False,
    base_dir: str | Path | None = None,
    secondary_base_dir: str | Path | None = None,
    allow_stale_mtp: bool = False,
    blend_alpha_bounds: tuple[float, float] = DEFAULT_BLEND_ALPHA_BOUNDS,
    blend_rel_tol: float = DEFAULT_BLEND_REL_TOL,
    stale_mtp_cos_threshold: float = DEFAULT_STALE_MTP_COS_THRESHOLD,
    stale_mtp_rel_diff_tol: float = DEFAULT_STALE_MTP_REL_DIFF_TOL,
    trunk_change_rel_tol: float = DEFAULT_TRUNK_CHANGE_REL_TOL,
    expected_modified_subsystems: Sequence[str] | None = None,
    min_edit_abs_tol: float = DEFAULT_MIN_EDIT_ABS_TOL,
    ple_sidecar_path: str | Path | None = None,
    l5_dir: str | Path | None = None,
    xort_dir: str | Path | None = None,
    mmap_embeddings: bool | None = None,
    resident_lm_head: bool | None = None,
    ple_resident: bool = False,
    declared_resident_bytes: int | None = None,
    declared_mmap_bytes: int | None = None,
    declared_total_bytes: int | None = None,
    byte_tolerance: int = DEFAULT_BYTE_TOLERANCE,
    max_probe_elems: int = DEFAULT_MAX_PROBE_ELEMS,
    allow_symlinks: bool = False,
    allow_base_symlinks: bool = False,
    raise_on_failure: bool = True,
) -> PackInvariantsReport:
    """Verify Qwen4 export & MTP structural invariants in `O(1)` CPU memory (`< 1 s`).

    Checks all four invariants fail-closed:
      1. MTP `hc_*` / `hyper_connection*` precision floor (`>= min_mtp_hc_bits`, default 8)
         plus `_REQUIRED_MTP_COMPONENTS` completeness whenever any `mtp.*` tensor exists.
      2. MTP weight-lineage sanity vs `base_dir` (and optional `secondary_base_dir`),
         catching naive `alpha * base + (1 - alpha) * secondary` blends and stale MTP copies.
      3. Non-zero edit-mask across `expected_modified_subsystems` vs `base_dir`.
      4. Exact disjoint resident-GPU vs CPU-mmap byte prefix-sum conservation and match
         against any declared byte totals in config/manifests/index/explicit kwargs.
    """
    t0 = time.perf_counter()

    min_bits = _require_int(min_mtp_hc_bits, "min_mtp_hc_bits", minimum=1)
    eff_require_mtp = _require_bool(require_mtp, "require_mtp")
    eff_allow_stale = _require_bool(allow_stale_mtp, "allow_stale_mtp")
    eff_ple_resident = _require_bool(ple_resident, "ple_resident")
    eff_allow_symlinks = _require_bool(allow_symlinks, "allow_symlinks")
    eff_allow_base_symlinks = _require_bool(allow_base_symlinks, "allow_base_symlinks")
    eff_raise = _require_bool(raise_on_failure, "raise_on_failure")
    if mmap_embeddings is not None:
        _require_bool(mmap_embeddings, "mmap_embeddings")
    if resident_lm_head is not None:
        _require_bool(resident_lm_head, "resident_lm_head")

    if (
        not isinstance(blend_alpha_bounds, (tuple, list))
        or len(blend_alpha_bounds) != 2
    ):
        raise ValueError(
            f"blend_alpha_bounds must be a 2-tuple (lo, hi), got {blend_alpha_bounds!r}"
        )
    alpha_lo = _require_finite_float(
        blend_alpha_bounds[0], "blend_alpha_bounds[0]", minimum=0.0, maximum=1.0, strict_min=True, strict_max=True
    )
    alpha_hi = _require_finite_float(
        blend_alpha_bounds[1], "blend_alpha_bounds[1]", minimum=0.0, maximum=1.0, strict_min=True, strict_max=True
    )
    if alpha_lo > alpha_hi:
        raise ValueError(
            f"blend_alpha_bounds lo ({alpha_lo}) must be <= hi ({alpha_hi})"
        )
    eff_blend_tol = _require_finite_float(blend_rel_tol, "blend_rel_tol", minimum=0.0)
    eff_stale_cos = _require_finite_float(
        stale_mtp_cos_threshold, "stale_mtp_cos_threshold", minimum=-1.0, maximum=1.0
    )
    eff_stale_rel = _require_finite_float(
        stale_mtp_rel_diff_tol, "stale_mtp_rel_diff_tol", minimum=0.0
    )
    eff_trunk_tol = _require_finite_float(
        trunk_change_rel_tol, "trunk_change_rel_tol", minimum=0.0
    )
    eff_min_edit_tol = _require_finite_float(
        min_edit_abs_tol, "min_edit_abs_tol", minimum=0.0
    )
    eff_byte_tol = _require_int(byte_tolerance, "byte_tolerance", minimum=0)
    eff_max_probe = _require_int(max_probe_elems, "max_probe_elems", minimum=16)

    if declared_resident_bytes is not None:
        _require_int(declared_resident_bytes, "declared_resident_bytes", minimum=0)
    if declared_mmap_bytes is not None:
        _require_int(declared_mmap_bytes, "declared_mmap_bytes", minimum=0)
    if declared_total_bytes is not None:
        _require_int(declared_total_bytes, "declared_total_bytes", minimum=0)

    subsystems = _normalize_subsystems(expected_modified_subsystems)
    if secondary_base_dir is not None and base_dir is None:
        raise ValueError("secondary_base_dir requires base_dir")
    if subsystems and base_dir is None:
        raise ValueError("expected_modified_subsystems requires base_dir")

    ckpt = _scan_checkpoint_dir(Path(checkpoint_dir), allow_symlinks=eff_allow_symlinks)

    overlay_stem_bpw: dict[str, float] = {}
    overlay_files: list[dict[str, Any]] = []
    overlay_payload_bytes = 0
    overlay_shard_paths: set[Path] = set()
    overlay_superseded_stems: set[str] = set()
    overlay_superseded_bias_stems: set[str] = set()
    overlay_superseded_moe_layers: set[int] = set()
    seen_overlay_roots: set[Path] = set(ckpt.scanned_shards)

    eff_l5_dir = (
        Path(l5_dir)
        if l5_dir is not None
        else (
            ckpt.root
            if (ckpt.root / "l5_manifest.json").exists()
            or (ckpt.root / "l5_manifest.json").is_symlink()
            else None
        )
    )
    if eff_l5_dir is not None:
        l5_res = _scan_optional_overlay_dir(
            eff_l5_dir,
            kind_name="l5",
            manifest_filename="l5_manifest.json",
            allow_symlinks=eff_allow_symlinks,
            already_scanned=seen_overlay_roots,
        )
        overlay_stem_bpw.update(l5_res.stem_to_bpw)
        overlay_files.extend(l5_res.file_records)
        overlay_payload_bytes += l5_res.total_payload_bytes
        overlay_shard_paths.update(l5_res.shard_paths)
        overlay_superseded_stems.update(l5_res.superseded_stems)
        overlay_superseded_bias_stems.update(l5_res.superseded_bias_stems)
        overlay_superseded_moe_layers.update(l5_res.superseded_moe_layers)
        seen_overlay_roots.update(l5_res.shard_paths)

    eff_xort_dir = (
        Path(xort_dir)
        if xort_dir is not None
        else (
            ckpt.root
            if (ckpt.root / "xort_manifest.json").exists()
            or (ckpt.root / "xort_manifest.json").is_symlink()
            else None
        )
    )
    if eff_xort_dir is not None:
        x_res = _scan_optional_overlay_dir(
            eff_xort_dir,
            kind_name="xort",
            manifest_filename="xort_manifest.json",
            allow_symlinks=eff_allow_symlinks,
            already_scanned=seen_overlay_roots,
        )
        overlay_stem_bpw.update(x_res.stem_to_bpw)
        overlay_files.extend(x_res.file_records)
        overlay_payload_bytes += x_res.total_payload_bytes
        overlay_shard_paths.update(x_res.shard_paths)
        overlay_superseded_stems.update(x_res.superseded_stems)
        overlay_superseded_bias_stems.update(x_res.superseded_bias_stems)
        overlay_superseded_moe_layers.update(x_res.superseded_moe_layers)
        seen_overlay_roots.update(x_res.shard_paths)

    violations: list[PackInvariantViolation] = []

    # Invariant 1: MTP HC precision floor + required components
    has_mtp, present_mtp, missing_mtp, mtp_hc_checks = _check_mtp_invariants(
        ckpt,
        min_mtp_hc_bits=min_bits,
        require_mtp=eff_require_mtp,
        overlay_stem_bpw=overlay_stem_bpw,
        violations=violations,
    )

    # Invariants 2 & 3 (when base_dir is supplied)
    trunk_modified: bool | None = None
    lineage_findings: list[MtpLineageFinding] = []
    subsystem_edits: list[SubsystemEditSummary] = []

    if base_dir is not None:
        try:
            base_ckpt = _scan_checkpoint_dir(
                Path(base_dir), allow_symlinks=eff_allow_base_symlinks
            )
        except ValueError as exc:
            if "symlink" in str(exc).lower():
                raise ValueError(f"{exc} (in base_dir)") from exc
            raise
        sec_ckpt = None
        if secondary_base_dir is not None:
            try:
                sec_ckpt = _scan_checkpoint_dir(
                    Path(secondary_base_dir), allow_symlinks=eff_allow_base_symlinks
                )
            except ValueError as exc:
                if "symlink" in str(exc).lower():
                    raise ValueError(f"{exc} (in secondary_base_dir)") from exc
                raise
        with ExitStack() as stack:
            cand_fps: dict[Path, Any] = {}
            base_fps: dict[Path, Any] = {}
            sec_fps: dict[Path, Any] = {}

            if has_mtp:
                trunk_modified, lineage_findings = _check_mtp_lineage(
                    ckpt,
                    base_ckpt,
                    sec_ckpt,
                    cand_fps=cand_fps,
                    base_fps=base_fps,
                    sec_fps=sec_fps,
                    stack=stack,
                    allow_symlinks=eff_allow_symlinks,
                    allow_base_symlinks=eff_allow_base_symlinks,
                    allow_stale_mtp=eff_allow_stale,
                    blend_alpha_bounds=(alpha_lo, alpha_hi),
                    blend_rel_tol=eff_blend_tol,
                    stale_mtp_cos_threshold=eff_stale_cos,
                    stale_mtp_rel_diff_tol=eff_stale_rel,
                    trunk_change_rel_tol=eff_trunk_tol,
                    max_probe_elems=eff_max_probe,
                    violations=violations,
                )

            if subsystems:
                subsystem_edits = _check_subsystem_edit_masks(
                    ckpt,
                    base_ckpt,
                    subsystems=subsystems,
                    cand_fps=cand_fps,
                    base_fps=base_fps,
                    stack=stack,
                    allow_symlinks=eff_allow_symlinks,
                    allow_base_symlinks=eff_allow_base_symlinks,
                    min_edit_abs_tol=eff_min_edit_tol,
                    max_probe_elems=eff_max_probe,
                    violations=violations,
                )

    # Invariant 4: Exact resident-vs-CPU-mmap byte prefix-sum accounting
    byte_accounting = _check_byte_accounting(
        ckpt,
        ple_sidecar_path=ple_sidecar_path,
        overlay_files=overlay_files,
        overlay_payload_bytes=overlay_payload_bytes,
        overlay_shard_paths=frozenset(overlay_shard_paths),
        overlay_superseded_stems=frozenset(overlay_superseded_stems),
        overlay_superseded_bias_stems=frozenset(overlay_superseded_bias_stems),
        overlay_superseded_moe_layers=frozenset(overlay_superseded_moe_layers),
        mmap_embeddings=mmap_embeddings,
        resident_lm_head=resident_lm_head,
        ple_resident=eff_ple_resident,
        declared_resident_bytes=declared_resident_bytes,
        declared_mmap_bytes=declared_mmap_bytes,
        declared_total_bytes=declared_total_bytes,
        byte_tolerance=eff_byte_tol,
        allow_symlinks=eff_allow_symlinks,
        violations=violations,
    )

    elapsed = float(time.perf_counter() - t0)
    report = PackInvariantsReport(
        checkpoint_dir=str(ckpt.root),
        passed=(len(violations) == 0),
        elapsed_sec=elapsed,
        has_mtp=has_mtp,
        present_mtp_components=present_mtp,
        missing_mtp_components=missing_mtp,
        mtp_hc_checks=mtp_hc_checks,
        mtp_lineage_findings=lineage_findings,
        trunk_modified_vs_base=trunk_modified,
        subsystem_edits=subsystem_edits,
        byte_accounting=byte_accounting,
        violations=violations,
    )
    if not report.passed and eff_raise:
        raise PackInvariantsError(report)
    return report
