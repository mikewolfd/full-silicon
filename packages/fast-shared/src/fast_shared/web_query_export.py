"""Production `.fsq1` (`FSQ00001`) Web query-encoder exporter, `FSWP0001` WordPiece codec, and pure-NumPy reference engine.

Implements the Wave 2 frozen binary ABI verbatim:
  - `.fsq1` (`b"FSQ00001"` + `<Q` canonical JSON header + 64B-aligned non-overlapping sections)
    supporting Tier-1 Transformer (`2L..6L`, `H % 64 == 0`, factorized `emb_proj`, pruned
    `vocab_remap_u32`, `gelu_4h` / `swiglu_2_67h`, `layernorm` / `rmsnorm`, `post` / `pre`,
    `learned` / `rope` `neox_half`, `cls_mean_gated` / `mean` / `cls`, `residual_mlp` / `linear` / `none`,
    per-channel symmetric `int8` `[-127, 127]`, group-64 `int4_g64` `split32_pair` with orthonormal
    block-64 Walsh-Hadamard `H_64`), Tier-0 `StaRSE`, and Tier-0 SAFE-QE `LUT-max` (`lutMax`).
  - `FSWP0001` compact binary WordPiece tokenizer container + pure-Python BERT/BGE WordPiece tokenizer.
  - Pure-NumPy FP32 AND simulated Safari-safe `wasm32-simd128` 15-bit `i16` (`i32x4_dot_i16x8`,
    overflow-free `<= 256`-element `i32` tiles -> `i64` for `int8`, 64-element `i32` groups for
    `int4_g64`) reference forward pass (`<= 1e-4` abs, `>= 0.9999` cosine parity).
  - Universal Query-PCA-256D (L2) orthogonal basis fitting/projection/serialization (`FSPCA001` / `.npz`).
  - Deterministic SAFE-QE `LUT-max` (`FSLUT001` and `.fsq1` `tier0_lut_max`) exporter enforcing all
    5 `fs-qtsb` guards (`agg == "max"` only, `maxDfRatio <= 0.05`, `maxExpTerms <= 8`, `wOrig >= 0.60`,
    vocab grounding).
  - Lazy MLX GPU training & quantization helpers (zero top-level `mlx`, `torch`, `pyarrow`, or
    `tokenizers` imports so `import fast_shared.web_query_export` stays MLX-free and `< 10 ms`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
from typing import Any
import unicodedata

import numpy as np

FSQ1_MAGIC: bytes = b"FSQ00001"
FSQ1_SCHEMA_VERSION: str = "1"
FSWP_V1_MAGIC: bytes = b"FSWP0001"
FSWP_V1_SCHEMA_VERSION: str = "1"
FSLUT_V1_MAGIC: bytes = b"FSLUT001"
FSLUT_V1_SCHEMA_VERSION: str = "1"
FSPCA_V1_MAGIC: bytes = b"FSPCA001"
FSPCA_V1_SCHEMA_VERSION: str = "1"
ALIGN_64: int = 64

BGE_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "

VALID_MODEL_KINDS: frozenset[str] = frozenset(
    {"tier0_starse", "tier0_lut_max", "tier0_hybrid", "tier1_transformer"}
)
VALID_CAPABILITIES: frozenset[str] = frozenset({"starse", "lut_max", "tier1"})
VALID_TENSOR_QUANTS: frozenset[str] = frozenset({"int8", "int4_g64", "f16"})
VALID_FFN_MODES: frozenset[str] = frozenset({"gelu_4h", "swiglu_2_67h"})
VALID_NORM_TYPES: frozenset[str] = frozenset({"layernorm", "rmsnorm"})
VALID_NORM_PLACEMENTS: frozenset[str] = frozenset({"post", "pre"})
VALID_POS_TYPES: frozenset[str] = frozenset({"learned", "rope"})
VALID_POOL_MODES: frozenset[str] = frozenset({"mean", "cls", "cls_mean_gated"})
VALID_HEAD_TYPES: frozenset[str] = frozenset({"none", "linear", "residual_mlp"})
VALID_TOKENIZER_KINDS: frozenset[str] = frozenset({"fsbpe001", "wordpiece"})

SAFE_QE_MAX_DF_RATIO: float = 0.05
SAFE_QE_MAX_EXP_TERMS: int = 8
SAFE_QE_MIN_W_ORIG: float = 0.60


# ---------------------------------------------------------------------------
# Strict integer / float / container framing helpers
# ---------------------------------------------------------------------------


def align64(n: int) -> int:
    """Round byte length up to the next 64-byte boundary."""
    v = _require_strict_int(n, "n")
    if v < 0:
        raise ValueError(f"align64 requires non-negative int, got {v}")
    return (v + 63) & ~63


def _require_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Expected strict bool for {name!r}, got {val!r}")
    return val


def _read_regular_file_nofollow(path: str | Path) -> bytes:
    """Read a regular file without following symlinks (`O_NOFOLLOW | O_NONBLOCK` + `S_ISREG`)."""
    in_path = Path(path)
    if in_path.is_symlink():
        raise ValueError(f"Refusing to read symlink path: {in_path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(os.fspath(in_path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP or in_path.is_symlink():
            raise ValueError(f"Refusing to read symlink path: {in_path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing to read non-regular file path: {in_path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _write_regular_file_nofollow(path: str | Path, data: bytes) -> Path:
    """Write a regular file while rejecting symlink or non-regular targets (`O_NOFOLLOW | O_NONBLOCK` + `S_ISREG`)."""
    dest = Path(path)
    try:
        lst = os.lstat(dest)
    except FileNotFoundError:
        lst = None
    if lst is not None:
        if stat.S_ISLNK(lst.st_mode):
            raise ValueError(f"Refusing to write through symlink path: {dest}")
        if not stat.S_ISREG(lst.st_mode):
            raise ValueError(f"Refusing to write non-regular file path: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_TRUNC
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(os.fspath(dest), flags, 0o644)
    except OSError as exc:
        if exc.errno == errno.ELOOP or dest.is_symlink():
            raise ValueError(f"Refusing to write through symlink path: {dest}") from exc
        if exc.errno == errno.ENXIO:
            raise ValueError(f"Refusing to write non-regular file path: {dest}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing to write non-regular file path: {dest}")
        mv = memoryview(data)
        written = 0
        while written < len(mv):
            n = os.write(fd, mv[written:])
            if n <= 0:
                raise OSError(f"Short write to {dest}")
            written += n
    finally:
        os.close(fd)
    return dest


def _require_strict_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Expected strict non-bool integer for {name!r}, got {val!r}")
    return int(val)


def _require_nonneg_int(val: Any, name: str) -> int:
    v = _require_strict_int(val, name)
    if v < 0:
        raise ValueError(f"Expected non-negative integer for {name!r}, got {v}")
    return v


def _require_pos_int(val: Any, name: str) -> int:
    v = _require_strict_int(val, name)
    if v <= 0:
        raise ValueError(f"Expected positive integer for {name!r}, got {v}")
    return v


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"Expected finite float for {name!r}, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Expected finite float for {name!r}, got {val!r}")
    return f


def _validate_json_numbers(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"Non-string JSON key at {path}: {k!r}")
            _validate_json_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _validate_json_numbers(item, f"{path}[{idx}]")


def _write_sectioned_blob(
    magic: bytes,
    base_header: Mapping[str, Any],
    sections: Mapping[str, bytes | bytearray | memoryview | np.ndarray],
) -> tuple[bytes, dict[str, Any], str]:
    if len(magic) != 8:
        raise ValueError(f"Container magic must be 8 bytes, got {magic!r}")
    _validate_json_numbers(dict(base_header))
    raw_secs: dict[str, bytes] = {}
    for name, payload in sections.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid section name: {name!r}")
        if isinstance(payload, np.ndarray):
            raw_secs[name] = np.ascontiguousarray(payload).tobytes()
        elif isinstance(payload, (bytes, bytearray, memoryview)):
            raw_secs[name] = bytes(payload)
        else:
            raise TypeError(f"Unsupported section payload type for {name!r}: {type(payload)!r}")

    sec_meta: dict[str, dict[str, int]] = {}
    hdr_bytes = b""
    final_header: dict[str, Any] = {}
    for _ in range(16):
        cand = dict(base_header)
        cand["sections"] = sec_meta
        hdr_bytes = json.dumps(
            cand, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        cursor = align64(16 + len(hdr_bytes))
        new_meta: dict[str, dict[str, int]] = {}
        for name, buf in raw_secs.items():
            off = align64(cursor)
            new_meta[name] = {"offset": off, "nbytes": len(buf)}
            cursor = off + len(buf)
        if new_meta == sec_meta:
            final_header = cand
            break
        sec_meta = new_meta
    else:
        raise RuntimeError(f"{magic.decode('ascii', errors='replace')} header offset fixpoint failed")

    out = bytearray()
    out.extend(magic)
    out.extend(struct.pack("<Q", len(hdr_bytes)))
    out.extend(hdr_bytes)
    for name, buf in raw_secs.items():
        off = sec_meta[name]["offset"]
        if off > len(out):
            out.extend(b"\x00" * (off - len(out)))
        if len(out) != off:
            raise AssertionError(f"Alignment bug for {name!r}: {len(out)} != {off}")
        out.extend(buf)
    raw_bytes = bytes(out)
    digest = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"
    return raw_bytes, final_header, digest


def _read_sectioned_blob(
    raw: bytes,
    *,
    expected_magic: bytes,
    expected_schema_version: str,
    source: str = "<bytes>",
) -> tuple[dict[str, Any], bytes]:
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError(f"Expected bytes-like input, got {type(raw)!r}")
    data = bytes(raw)
    if len(data) < 16 or data[:8] != expected_magic:
        raise ValueError(
            f"Invalid container magic in {source}: expected {expected_magic!r}, got {data[:8]!r}"
        )
    hdr_len = struct.unpack_from("<Q", data, 8)[0]
    if hdr_len == 0 or 16 + hdr_len > len(data):
        raise ValueError(f"Truncated or empty container header in {source}: hdr_len={hdr_len}, len={len(data)}")
    try:
        header = json.loads(data[16 : 16 + hdr_len].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed UTF-8 JSON header in {source}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Container header must be a JSON object in {source}")
    _validate_json_numbers(header)
    if header.get("schemaVersion") != expected_schema_version:
        raise ValueError(
            f"Unsupported schemaVersion={header.get('schemaVersion')!r} in {source} "
            f"(expected {expected_schema_version!r})"
        )
    secs = header.get("sections")
    if not isinstance(secs, dict):
        raise ValueError(f"Missing or invalid 'sections' dict in {source}")

    spans: list[tuple[int, int, str]] = []
    for name, meta in secs.items():
        if not isinstance(name, str) or not name or not isinstance(meta, dict):
            raise ValueError(f"Invalid section descriptor {name!r} in {source}")
        off = _require_nonneg_int(meta.get("offset"), f"sections.{name}.offset")
        nb = _require_nonneg_int(meta.get("nbytes"), f"sections.{name}.nbytes")
        if off < 16 + hdr_len:
            raise ValueError(
                f"Section {name!r} offset {off} overlaps header end {16 + hdr_len} in {source}"
            )
        if (off & 63) != 0:
            raise ValueError(f"Section {name!r} offset {off} is not 64B-aligned in {source}")
        if off + nb > len(data):
            raise ValueError(
                f"Section {name!r} [{off}, {off + nb}) exceeds file size {len(data)} in {source}"
            )
        spans.append((off, off + nb, name))
    spans.sort()
    for i in range(1, len(spans)):
        if spans[i][0] < spans[i - 1][1]:
            raise ValueError(
                f"Overlapping sections {spans[i - 1][2]!r} and {spans[i][2]!r} in {source}"
            )
    return header, data


def slice_section(header: Mapping[str, Any], raw: bytes, name: str) -> bytes:
    """Slice a validated binary section payload out of a container buffer."""
    secs = header["sections"]
    if name not in secs:
        raise KeyError(f"Missing section {name!r}")
    meta = secs[name]
    off, nb = int(meta["offset"]), int(meta["nbytes"])
    return raw[off : off + nb]


def _check_section_bytes(header: Mapping[str, Any], name: str, expected_nbytes: int, source: str) -> None:
    secs = header["sections"]
    if name not in secs:
        raise ValueError(f"Missing required section {name!r} in {source}")
    got = int(secs[name]["nbytes"])
    if got != expected_nbytes:
        raise ValueError(
            f"Section {name!r} byte length {got} != expected {expected_nbytes} in {source}"
        )


def _validate_fsq1_semantics(header: Mapping[str, Any], raw: bytes, source: str) -> None:
    """Strict fail-closed semantic validation of `.fsq1` header and section payloads."""
    model_kind = header.get("modelKind")
    if model_kind not in VALID_MODEL_KINDS:
        raise ValueError(f"Invalid FSQ1 modelKind={model_kind!r} in {source}")
    caps = header.get("capabilities")
    if not isinstance(caps, list) or not caps or any(c not in VALID_CAPABILITIES for c in caps):
        raise ValueError(f"Invalid FSQ1 capabilities={caps!r} in {source}")
    if len(set(caps)) != len(caps):
        raise ValueError(f"Duplicate FSQ1 capabilities={caps!r} in {source}")
    out_dim = _require_pos_int(header.get("outputDim"), "outputDim")
    if "l2NormalizeOutput" in header and not isinstance(header["l2NormalizeOutput"], bool):
        raise ValueError(f"Invalid l2NormalizeOutput={header['l2NormalizeOutput']!r} in {source}")

    # Track logical section bindings to prevent duplicate logical reuse where disallowed
    used_sections: set[str] = set()

    def _claim(sec_name: str, expected_nbytes: int | None = None) -> None:
        if sec_name not in header["sections"]:
            raise ValueError(f"Missing section {sec_name!r} in {source}")
        if sec_name in used_sections:
            raise ValueError(f"Duplicate logical section binding {sec_name!r} in {source}")
        used_sections.add(sec_name)
        if expected_nbytes is not None:
            _check_section_bytes(header, sec_name, expected_nbytes, source)

    # Tokenizer validation (if present)
    tok = header.get("tokenizer")
    if tok is not None:
        if not isinstance(tok, dict):
            raise ValueError(f"Invalid tokenizer descriptor in {source}")
        tkind = tok.get("kind")
        if tkind not in VALID_TOKENIZER_KINDS:
            raise ValueError(f"Unsupported tokenizer.kind={tkind!r} in {source}")
        tvs = _require_pos_int(tok.get("vocabSize"), "tokenizer.vocabSize")
        _require_pos_int(tok.get("maxSeqLen"), "tokenizer.maxSeqLen")
        for fld in ("clsTokenId", "sepTokenId", "padTokenId", "unkTokenId"):
            tid_v = _require_nonneg_int(tok.get(fld), f"tokenizer.{fld}")
            if tid_v >= tvs:
                raise ValueError(f"tokenizer.{fld}={tid_v} >= tokenizer.vocabSize={tvs} in {source}")
        for bfld in ("addSpecialTokens", "stripSpecialForStatic", "doLowerCase", "stripAccents"):
            if bfld in tok:
                _require_strict_bool(tok[bfld], f"tokenizer.{bfld}")
        if "maxInputCharsPerWord" in tok:
            _require_pos_int(tok["maxInputCharsPerWord"], "tokenizer.maxInputCharsPerWord")
        for sfld in ("continuingSubwordPrefix", "queryPrefix"):
            if sfld in tok and not isinstance(tok[sfld], str):
                raise ValueError(f"Expected string for tokenizer.{sfld}, got {tok[sfld]!r} in {source}")
        if tkind == "wordpiece" and (
            tok.get("vocabOffsetsSection") is not None or tok.get("vocabUtf8Section") is not None
        ):
            off_sec = tok.get("vocabOffsetsSection")
            utf_sec = tok.get("vocabUtf8Section")
            if not isinstance(off_sec, str) or not off_sec or not isinstance(utf_sec, str) or not utf_sec:
                raise ValueError(f"Incomplete embedded wordpiece section names in {source}")
            _claim(off_sec, (tvs + 1) * 4)
            _claim(utf_sec)
            offs = np.frombuffer(slice_section(header, raw, off_sec), dtype="<u4")
            utf_bytes = slice_section(header, raw, utf_sec)
            if int(offs[0]) != 0 or int(offs[-1]) != len(utf_bytes) or bool(np.any(offs[1:] < offs[:-1])):
                raise ValueError(f"Corrupt embedded wordpiece offsets in {source}")
            unpack_wordpiece_vocab_sections(offs, utf_bytes)
        elif tkind == "fsbpe001" and tok.get("embeddedSection") is not None:
            emb_sec = tok.get("embeddedSection")
            if not isinstance(emb_sec, str) or not emb_sec:
                raise ValueError(f"Invalid fsbpe001 embeddedSection={emb_sec!r} in {source}")
            _claim(emb_sec)

    # Tier-0 StaRSE validation
    if "starse" in caps:
        scfg = header.get("starse")
        if not isinstance(scfg, dict):
            raise ValueError(f"Missing 'starse' descriptor in {source}")
        svs = _require_pos_int(scfg.get("vocabSize"), "starse.vocabSize")
        sdim = _require_pos_int(scfg.get("dim"), "starse.dim")
        if sdim % 64 != 0:
            raise ValueError(f"starse.dim={sdim} must be divisible by 64 in {source}")
        if sdim != out_dim:
            raise ValueError(f"starse.dim={sdim} != outputDim={out_dim} in {source}")
        if scfg.get("bitOrder") != "msb_first":
            raise ValueError(f"Unsupported starse.bitOrder={scfg.get('bitOrder')!r} in {source}")
        if "scaleInvSqrtDim" in scfg:
            _require_strict_bool(scfg["scaleInvSqrtDim"], "starse.scaleInvSqrtDim")
        signs_sec = scfg.get("signsSection")
        norms_sec = scfg.get("normsSection")
        if not isinstance(signs_sec, str) or not signs_sec or not isinstance(norms_sec, str) or not norms_sec:
            raise ValueError(f"Invalid starse section names in {source}")
        _claim(signs_sec, svs * (sdim // 8))
        _claim(norms_sec, svs * 2)
        norms = np.frombuffer(slice_section(header, raw, norms_sec), dtype="<f2").astype(np.float32)
        if not bool(np.all(np.isfinite(norms))) or bool(np.any(norms < 0.0)):
            raise ValueError(f"starse_norms_f16 must be finite and >= 0 in {source}")
        if scfg.get("vocabRemapSection") is not None:
            remap_sec = scfg["vocabRemapSection"]
            if not isinstance(remap_sec, str) or not remap_sec:
                raise ValueError(f"Invalid starse.vocabRemapSection={remap_sec!r} in {source}")
            _claim(remap_sec)
            remap_bytes = slice_section(header, raw, remap_sec)
            if len(remap_bytes) == 0 or len(remap_bytes) % 4 != 0:
                raise ValueError(
                    f"starse.vocabRemapSection {remap_sec!r} length {len(remap_bytes)} must be positive and divisible by 4 in {source}"
                )
            if tok is not None:
                tok_vs_s = _require_pos_int(tok.get("vocabSize"), "tokenizer.vocabSize")
                if len(remap_bytes) != tok_vs_s * 4:
                    raise ValueError(
                        f"starse.vocabRemapSection {remap_sec!r} length {len(remap_bytes)} != tokenizer.vocabSize*4 ({tok_vs_s * 4}) in {source}"
                    )
            remap_arr = np.frombuffer(remap_bytes, dtype="<u4")
            if remap_arr.size > 0 and int(remap_arr.max()) >= svs:
                raise ValueError(f"starse.vocabRemapSection target >= starse.vocabSize={svs} in {source}")

    # Tier-0 SAFE-QE LUT-max validation (fail closed!)
    if "lut_max" in caps or header.get("lutMax") is not None:
        lcfg = header.get("lutMax")
        if not isinstance(lcfg, dict):
            raise ValueError(f"Missing 'lutMax' descriptor in {source}")
        if lcfg.get("agg") != "max":
            raise ValueError(
                f"FSQ1 lutMax strictly requires agg='max' (got {lcfg.get('agg')!r}) in {source}"
            )
        lvs = _require_nonneg_int(lcfg.get("vocabSize"), "lutMax.vocabSize")
        _require_nonneg_int(lcfg.get("numDocs"), "lutMax.numDocs")
        tid_bytes = _require_strict_int(lcfg.get("tidBytes"), "lutMax.tidBytes")
        if tid_bytes not in (2, 4):
            raise ValueError(f"Invalid lutMax.tidBytes={tid_bytes} in {source}")
        w_scale = _require_finite_float(lcfg.get("weightScale"), "lutMax.weightScale")
        if w_scale < 0.0:
            raise ValueError(f"Invalid lutMax.weightScale={w_scale} in {source}")
        max_df_ratio = _require_finite_float(lcfg.get("maxDfRatio"), "lutMax.maxDfRatio")
        if max_df_ratio <= 0.0 or max_df_ratio > SAFE_QE_MAX_DF_RATIO:
            raise ValueError(
                f"SAFE-QE bound violated: lutMax.maxDfRatio={max_df_ratio} outside (0, {SAFE_QE_MAX_DF_RATIO}]"
            )
        max_exp = _require_nonneg_int(lcfg.get("maxExpTerms"), "lutMax.maxExpTerms")
        if max_exp > SAFE_QE_MAX_EXP_TERMS:
            raise ValueError(
                f"SAFE-QE bound violated: lutMax.maxExpTerms={max_exp} > {SAFE_QE_MAX_EXP_TERMS}"
            )
        w_orig = _require_finite_float(lcfg.get("wOrig"), "lutMax.wOrig")
        if w_orig < SAFE_QE_MIN_W_ORIG or w_orig > 1.0:
            raise ValueError(
                f"SAFE-QE bound violated: lutMax.wOrig={w_orig} outside [{SAFE_QE_MIN_W_ORIG}, 1.0]"
            )
        _claim("lut_term_df_u32", lvs * 4)
        _claim("lut_offsets_u32", (lvs + 1) * 4)
        offs = np.frombuffer(slice_section(header, raw, "lut_offsets_u32"), dtype="<u4")
        if int(offs[0]) != 0 or bool(np.any(offs[1:] < offs[:-1])):
            raise ValueError(f"Corrupt lut_offsets_u32 in {source}")
        n_ent = int(offs[-1])
        _claim("lut_tids", n_ent * tid_bytes)
        _claim("lut_weights_u8", n_ent)
        if n_ent > 0:
            tid_dt = "<u2" if tid_bytes == 2 else "<u4"
            tids = np.frombuffer(slice_section(header, raw, "lut_tids"), dtype=tid_dt)
            if int(tids.max()) >= lvs:
                raise ValueError(f"lut_tids contains out-of-range tid >= vocabSize={lvs} in {source}")

    # Tier-1 Transformer validation
    if "tier1" in caps:
        cfg = header.get("transformer")
        tensors = header.get("tensors")
        if not isinstance(cfg, dict) or not isinstance(tensors, dict):
            raise ValueError(f"Missing 'transformer' or 'tensors' in {source}")
        num_layers = _require_pos_int(cfg.get("numLayers"), "transformer.numLayers")
        if num_layers > 6:
            raise ValueError(f"transformer.numLayers={num_layers} outside 1..=6 in {source}")
        hidden = _require_pos_int(cfg.get("hiddenDim"), "transformer.hiddenDim")
        emb_dim = _require_pos_int(cfg.get("embedDim"), "transformer.embedDim")
        vocab_size = _require_pos_int(cfg.get("vocabSize"), "transformer.vocabSize")
        tok_vocab_size = _require_pos_int(cfg.get("tokenizerVocabSize"), "transformer.tokenizerVocabSize")
        num_heads = _require_pos_int(cfg.get("numHeads"), "transformer.numHeads")
        head_dim = _require_pos_int(cfg.get("headDim"), "transformer.headDim")
        ffn_dim = _require_pos_int(cfg.get("ffnDim"), "transformer.ffnDim")
        max_pos = _require_pos_int(cfg.get("maxPos"), "transformer.maxPos")
        norm_eps = _require_finite_float(cfg.get("normEps"), "transformer.normEps")
        if hidden % 64 != 0 or emb_dim % 64 != 0 or emb_dim > hidden:
            raise ValueError(
                f"Invalid hiddenDim={hidden} / embedDim={emb_dim} (require % 64 == 0 and E <= H) in {source}"
            )
        if num_heads * head_dim != hidden or (head_dim & 1) != 0:
            raise ValueError(
                f"Invalid numHeads={num_heads}, headDim={head_dim}, hiddenDim={hidden} in {source}"
            )
        if norm_eps <= 0.0:
            raise ValueError(f"transformer.normEps must be > 0, got {norm_eps} in {source}")
        ffn_mode = cfg.get("ffnMode")
        norm_type = cfg.get("normType")
        norm_placement = cfg.get("normPlacement")
        pos_type = cfg.get("posType")
        pool_mode = cfg.get("poolMode")
        head_type = cfg.get("headType")
        if ffn_mode not in VALID_FFN_MODES:
            raise ValueError(f"Invalid ffnMode={ffn_mode!r} in {source}")
        if ffn_mode == "swiglu_2_67h" and ffn_dim % 64 != 0:
            raise ValueError(f"swiglu_2_67h requires ffnDim % 64 == 0, got {ffn_dim} in {source}")
        if norm_type not in VALID_NORM_TYPES:
            raise ValueError(f"Invalid normType={norm_type!r} in {source}")
        if norm_placement not in VALID_NORM_PLACEMENTS:
            raise ValueError(f"Invalid normPlacement={norm_placement!r} in {source}")
        if pos_type not in VALID_POS_TYPES:
            raise ValueError(f"Invalid posType={pos_type!r} in {source}")
        if pos_type == "rope":
            theta = _require_finite_float(cfg.get("ropeTheta"), "transformer.ropeTheta")
            if theta <= 0.0:
                raise ValueError(f"ropeTheta must be > 0, got {theta}")
            if cfg.get("ropeStyle") != "neox_half":
                raise ValueError(f"Unsupported ropeStyle={cfg.get('ropeStyle')!r}")
        if pool_mode not in VALID_POOL_MODES:
            raise ValueError(f"Invalid poolMode={pool_mode!r} in {source}")
        if head_type not in VALID_HEAD_TYPES:
            raise ValueError(f"Invalid headType={head_type!r} in {source}")
        if head_type == "none" and out_dim != hidden:
            raise ValueError(f"headType='none' requires outputDim==hiddenDim ({out_dim} != {hidden})")
        res_hidden = _require_nonneg_int(cfg.get("resHiddenDim", 0), "transformer.resHiddenDim")
        if head_type == "residual_mlp" and res_hidden <= 0:
            raise ValueError(f"headType='residual_mlp' requires resHiddenDim > 0 in {source}")

        has_emb_proj = _require_strict_bool(cfg.get("hasEmbProj", False), "transformer.hasEmbProj")
        if emb_dim != hidden and not has_emb_proj:
            raise ValueError(f"embedDim={emb_dim} != hiddenDim={hidden} requires hasEmbProj=true")
        has_vocab_remap = _require_strict_bool(cfg.get("hasVocabRemap", False), "transformer.hasVocabRemap")
        unk_row = _require_nonneg_int(cfg.get("unkRow", 0), "transformer.unkRow")
        if unk_row >= vocab_size:
            raise ValueError(f"transformer.unkRow={unk_row} >= vocabSize={vocab_size} in {source}")
        if has_vocab_remap:
            _claim("vocab_remap_u32", tok_vocab_size * 4)
            remap = np.frombuffer(slice_section(header, raw, "vocab_remap_u32"), dtype="<u4")
            if remap.size > 0 and int(remap.max()) >= vocab_size:
                raise ValueError(f"vocab_remap_u32 target >= vocabSize={vocab_size} in {source}")

        uses_int4 = any(
            cfg.get(k) == "int4_g64" for k in ("embQuant", "bodyQuant", "headQuant")
        ) or any(
            isinstance(d, dict) and d.get("quant") == "int4_g64" for d in tensors.values()
        )
        if uses_int4:
            if _require_strict_int(cfg.get("int4GroupSize"), "transformer.int4GroupSize") != 64:
                raise ValueError(
                    f"Unsupported transformer.int4GroupSize={cfg.get('int4GroupSize')!r} (must be 64) in {source}"
                )
            if cfg.get("int4NibbleLayout") != "split32_pair":
                raise ValueError(
                    f"Unsupported transformer.int4NibbleLayout={cfg.get('int4NibbleLayout')!r} (must be 'split32_pair') in {source}"
                )

        def _validate_tensor(tname: str, exp_rows: int, exp_cols: int) -> None:
            if tname not in tensors or not isinstance(tensors[tname], dict):
                raise ValueError(f"Missing tensor descriptor {tname!r} in {source}")
            desc = tensors[tname]
            qmode = desc.get("quant")
            if qmode not in VALID_TENSOR_QUANTS:
                raise ValueError(f"Invalid quant={qmode!r} for tensor {tname!r} in {source}")
            shape = desc.get("shape")
            if (
                not isinstance(shape, list)
                or len(shape) != 2
                or _require_pos_int(shape[0], f"tensors.{tname}.shape[0]") != exp_rows
                or _require_pos_int(shape[1], f"tensors.{tname}.shape[1]") != exp_cols
            ):
                raise ValueError(
                    f"Tensor {tname!r} shape {shape!r} != [{exp_rows}, {exp_cols}] in {source}"
                )
            had = desc.get("hadamard", False)
            if not isinstance(had, bool):
                raise ValueError(f"Invalid hadamard flag for tensor {tname!r} in {source}")
            if had and exp_cols % 64 != 0:
                raise ValueError(f"Tensor {tname!r} hadamard=true requires cols % 64 == 0")
            data_sec = desc.get("data")
            if not isinstance(data_sec, str) or not data_sec:
                raise ValueError(f"Tensor {tname!r} requires string data section name in {source}")
            scales_sec = desc.get("scales")
            bias_sec = desc.get("bias")
            if qmode == "int8":
                _claim(data_sec, exp_rows * exp_cols)
                q_vals = np.frombuffer(slice_section(header, raw, data_sec), dtype=np.int8)
                if q_vals.size > 0 and int(q_vals.min()) < -127:
                    raise ValueError(f"Tensor {tname!r} int8 data contains forbidden -128 in {source}")
                if not isinstance(scales_sec, str):
                    raise ValueError(f"Tensor {tname!r} int8 requires scales section")
                _claim(scales_sec, exp_rows * 2)
                s_vals = np.frombuffer(slice_section(header, raw, scales_sec), dtype="<f2").astype(np.float32)
                if not bool(np.all(np.isfinite(s_vals))) or bool(np.any(s_vals <= 0.0)):
                    raise ValueError(f"Tensor {tname!r} scales must be finite and > 0 in {source}")
            elif qmode == "int4_g64":
                if exp_cols % 64 != 0:
                    raise ValueError(f"Tensor {tname!r} int4_g64 requires cols % 64 == 0")
                _claim(data_sec, exp_rows * (exp_cols // 2))
                if not isinstance(scales_sec, str):
                    raise ValueError(f"Tensor {tname!r} int4_g64 requires scales section")
                _claim(scales_sec, exp_rows * (exp_cols // 64) * 2)
                s_vals = np.frombuffer(slice_section(header, raw, scales_sec), dtype="<f2").astype(np.float32)
                if not bool(np.all(np.isfinite(s_vals))) or bool(np.any(s_vals <= 0.0)):
                    raise ValueError(f"Tensor {tname!r} scales must be finite and > 0 in {source}")
            else:  # f16
                _claim(data_sec, exp_rows * exp_cols * 2)
                if scales_sec is not None:
                    raise ValueError(f"Tensor {tname!r} f16 must have scales=null")
                f16_vals = np.frombuffer(slice_section(header, raw, data_sec), dtype="<f2").astype(np.float32)
                if not bool(np.all(np.isfinite(f16_vals))):
                    raise ValueError(f"Tensor {tname!r} f16 data contains non-finite values in {source}")
            if bias_sec is not None:
                if not isinstance(bias_sec, str) or not bias_sec:
                    raise ValueError(f"Tensor {tname!r} bias must be a non-empty string section name in {source}")
                _claim(bias_sec, exp_rows * 2)
                b_vals = np.frombuffer(slice_section(header, raw, bias_sec), dtype="<f2").astype(np.float32)
                if not bool(np.all(np.isfinite(b_vals))):
                    raise ValueError(f"Tensor {tname!r} bias contains non-finite values in {source}")

        def _validate_norm(prefix: str, dim: int) -> None:
            _claim(f"{prefix}_w16", dim * 2)
            w_vals = np.frombuffer(slice_section(header, raw, f"{prefix}_w16"), dtype="<f2").astype(np.float32)
            if not bool(np.all(np.isfinite(w_vals))):
                raise ValueError(f"Norm {prefix}_w16 contains non-finite values in {source}")
            if norm_type == "layernorm":
                _claim(f"{prefix}_b16", dim * 2)
                b_vals = np.frombuffer(slice_section(header, raw, f"{prefix}_b16"), dtype="<f2").astype(np.float32)
                if not bool(np.all(np.isfinite(b_vals))):
                    raise ValueError(f"Norm {prefix}_b16 contains non-finite values in {source}")

        _validate_tensor("word_emb", vocab_size, emb_dim)
        if has_emb_proj:
            _validate_tensor("emb_proj", hidden, emb_dim)
        if pos_type == "learned":
            _claim("pos_emb_f16", max_pos * hidden * 2)
            p_vals = np.frombuffer(slice_section(header, raw, "pos_emb_f16"), dtype="<f2").astype(np.float32)
            if not bool(np.all(np.isfinite(p_vals))):
                raise ValueError(f"pos_emb_f16 contains non-finite values in {source}")
        if "emb_ln_w16" in header["sections"]:
            _validate_norm("emb_ln", hidden)

        for li in range(num_layers):
            lp = f"layers.{li}"
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _validate_tensor(f"{lp}.{proj}", hidden, hidden)
            _validate_norm(f"{lp}.ln1", hidden)
            if ffn_mode == "gelu_4h":
                _validate_tensor(f"{lp}.fc1", ffn_dim, hidden)
                _validate_tensor(f"{lp}.fc2", hidden, ffn_dim)
            else:
                _validate_tensor(f"{lp}.gate_proj", ffn_dim, hidden)
                _validate_tensor(f"{lp}.up_proj", ffn_dim, hidden)
                _validate_tensor(f"{lp}.down_proj", hidden, ffn_dim)
            _validate_norm(f"{lp}.ln2", hidden)

        if "final_ln_w16" in header["sections"]:
            _validate_norm("final_ln", hidden)
        if pool_mode == "cls_mean_gated":
            _claim("mean_gate_f16", hidden * 2)
            mg_vals = np.frombuffer(slice_section(header, raw, "mean_gate_f16"), dtype="<f2").astype(np.float32)
            if not bool(np.all(np.isfinite(mg_vals))):
                raise ValueError(f"mean_gate_f16 contains non-finite values in {source}")
        if head_type == "linear":
            _validate_tensor("head_lin", out_dim, hidden)
        elif head_type == "residual_mlp":
            _validate_tensor("head_lin", out_dim, hidden)
            _validate_tensor("res_fc1", res_hidden, hidden)
            _validate_norm("res_ln", res_hidden)
            _validate_tensor("res_fc2", out_dim, res_hidden)


def write_fsq1_container(
    out_path: str | Path,
    base_header: Mapping[str, Any],
    sections: Mapping[str, bytes | bytearray | memoryview | np.ndarray],
) -> tuple[Path, int, str]:
    """Write a validated 64B-aligned `.fsq1` (`b'FSQ00001'`) container to disk."""
    raw_bytes, final_header, digest = _write_sectioned_blob(FSQ1_MAGIC, base_header, sections)
    _validate_fsq1_semantics(final_header, raw_bytes, str(out_path))
    dest = _write_regular_file_nofollow(out_path, raw_bytes)
    return dest, len(raw_bytes), digest


def read_fsq1_container(path_or_bytes: str | Path | bytes | bytearray | memoryview) -> tuple[dict[str, Any], bytes]:
    """Fail-closed `.fsq1` parser validating magic, bounds, 64B alignment, non-overlap, and schema invariants."""
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes)
        raw = _read_regular_file_nofollow(p)
        source = str(p)
    else:
        raw = bytes(path_or_bytes)
        source = "<bytes>"
    header, data = _read_sectioned_blob(
        raw,
        expected_magic=FSQ1_MAGIC,
        expected_schema_version=FSQ1_SCHEMA_VERSION,
        source=source,
    )
    _validate_fsq1_semantics(header, data, source)
    return header, data


# ---------------------------------------------------------------------------
# FSWP0001 Compact Binary WordPiece Container + Pure-Python WordPiece Tokenizer
# ---------------------------------------------------------------------------


def _is_whitespace_char(ch: str) -> bool:
    if ch in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(ch) == "Zs"


def _is_control_char(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    cat = unicodedata.category(ch)
    return cat.startswith("C")


def _is_punctuation_char(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _is_chinese_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def pack_wordpiece_vocab_sections(vocab_tokens: Sequence[str]) -> tuple[np.ndarray, bytes]:
    """Encode ordered vocab tokens into `(<u4[V+1] vocab_offsets_u32, utf8_bytes)`."""
    n = len(vocab_tokens)
    offs = np.zeros(n + 1, dtype="<u4")
    buf = bytearray()
    for i, tok in enumerate(vocab_tokens):
        b = str(tok).encode("utf-8")
        buf.extend(b)
        offs[i + 1] = len(buf)
    return offs, bytes(buf)


def unpack_wordpiece_vocab_sections(offsets_u32: np.ndarray, utf8_bytes: bytes) -> list[str]:
    """Decode `vocab_offsets_u32` + `vocab_utf8` back into the ordered token string list."""
    offs = np.asarray(offsets_u32, dtype="<u4")
    if offs.ndim != 1 or offs.size == 0 or int(offs[0]) != 0 or int(offs[-1]) != len(utf8_bytes):
        raise ValueError("Invalid WordPiece vocab offsets")
    if bool(np.any(offs[1:] < offs[:-1])):
        raise ValueError("Non-monotonic WordPiece vocab offsets")
    tokens: list[str] = []
    for i in range(offs.size - 1):
        tokens.append(utf8_bytes[int(offs[i]) : int(offs[i + 1])].decode("utf-8"))
    return tokens


def load_wordpiece_vocab(path: str | Path) -> list[str]:
    """Load ordered WordPiece vocab from `vocab.txt`, HuggingFace `tokenizer.json`, or `FSWP0001`."""
    p = Path(path)
    raw = _read_regular_file_nofollow(p)
    if raw[:8] == FSWP_V1_MAGIC:
        return WordPieceTokenizer.open_fswp(raw).vocab
    text = raw.decode("utf-8")
    if p.suffix == ".json":
        obj = json.loads(text)
        vmap = obj["model"]["vocab"]
        ordered = [""] * len(vmap)
        for tok, idx in vmap.items():
            ordered[int(idx)] = str(tok)
        return ordered
    return text.splitlines()


def pack_fswp0001(
    vocab_tokens: Sequence[str],
    out_path: str | Path,
    *,
    max_seq_len: int = 128,
    cls_token_id: int = 101,
    sep_token_id: int = 102,
    pad_token_id: int = 0,
    unk_token_id: int = 100,
    add_special_tokens: bool = True,
    strip_special_for_static: bool = True,
    do_lower_case: bool = True,
    strip_accents: bool = True,
    continuing_subword_prefix: str = "##",
    max_input_chars_per_word: int = 100,
    query_prefix: str = "",
) -> tuple[Path, int, str]:
    """Write a standalone 64B-aligned `FSWP0001` compact binary WordPiece tokenizer container."""
    vs = len(vocab_tokens)
    if vs <= 0:
        raise ValueError("vocab_tokens must be non-empty")
    for name, tid in (
        ("cls_token_id", cls_token_id),
        ("sep_token_id", sep_token_id),
        ("pad_token_id", pad_token_id),
        ("unk_token_id", unk_token_id),
    ):
        v_tid = _require_nonneg_int(tid, name)
        if v_tid >= vs:
            raise ValueError(f"{name}={v_tid} out of range for vocab_size={vs}")
    offs, utf8_buf = pack_wordpiece_vocab_sections(vocab_tokens)
    header: dict[str, Any] = {
        "schemaVersion": FSWP_V1_SCHEMA_VERSION,
        "kind": "wordpiece",
        "vocabSize": vs,
        "maxSeqLen": _require_pos_int(max_seq_len, "max_seq_len"),
        "clsTokenId": _require_nonneg_int(cls_token_id, "cls_token_id"),
        "sepTokenId": _require_nonneg_int(sep_token_id, "sep_token_id"),
        "padTokenId": _require_nonneg_int(pad_token_id, "pad_token_id"),
        "unkTokenId": _require_nonneg_int(unk_token_id, "unk_token_id"),
        "addSpecialTokens": _require_strict_bool(add_special_tokens, "add_special_tokens"),
        "stripSpecialForStatic": _require_strict_bool(strip_special_for_static, "strip_special_for_static"),
        "doLowerCase": _require_strict_bool(do_lower_case, "do_lower_case"),
        "stripAccents": _require_strict_bool(strip_accents, "strip_accents"),
        "continuingSubwordPrefix": str(continuing_subword_prefix),
        "maxInputCharsPerWord": _require_pos_int(max_input_chars_per_word, "max_input_chars_per_word"),
        "queryPrefix": str(query_prefix),
    }
    raw_bytes, _, digest = _write_sectioned_blob(
        FSWP_V1_MAGIC,
        header,
        {"vocab_offsets_u32": offs, "vocab_utf8": utf8_buf},
    )
    dest = _write_regular_file_nofollow(out_path, raw_bytes)
    return dest, len(raw_bytes), digest


class WordPieceTokenizer:
    """Pure-Python BERT/BGE WordPiece tokenizer with 100% parity to HuggingFace `BertNormalizer` + `BertPreTokenizer`.

    Supports loading directly from `FSWP0001` standalone files, `.fsq1` embedded sections, or `vocab.txt`.
    """

    def __init__(
        self,
        vocab: Sequence[str],
        *,
        max_seq_len: int = 128,
        cls_token_id: int = 101,
        sep_token_id: int = 102,
        pad_token_id: int = 0,
        unk_token_id: int = 100,
        add_special_tokens: bool = True,
        strip_special_for_static: bool = True,
        do_lower_case: bool = True,
        strip_accents: bool = True,
        continuing_subword_prefix: str = "##",
        max_input_chars_per_word: int = 100,
        query_prefix: str = "",
        handle_chinese_chars: bool = True,
    ) -> None:
        self.vocab: list[str] = [str(t) for t in vocab]
        self.vocab_size: int = len(self.vocab)
        if self.vocab_size <= 0:
            raise ValueError("WordPieceTokenizer vocab must be non-empty")
        self._tok2id: dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}
        self.max_seq_len = _require_pos_int(max_seq_len, "max_seq_len")
        self.cls_token_id = _require_nonneg_int(cls_token_id, "cls_token_id")
        self.sep_token_id = _require_nonneg_int(sep_token_id, "sep_token_id")
        self.pad_token_id = _require_nonneg_int(pad_token_id, "pad_token_id")
        self.unk_token_id = _require_nonneg_int(unk_token_id, "unk_token_id")
        for name, tid in (
            ("cls_token_id", self.cls_token_id),
            ("sep_token_id", self.sep_token_id),
            ("pad_token_id", self.pad_token_id),
            ("unk_token_id", self.unk_token_id),
        ):
            if tid >= self.vocab_size:
                raise ValueError(f"{name}={tid} out of range for vocab_size={self.vocab_size}")
        self.add_special_tokens = _require_strict_bool(add_special_tokens, "add_special_tokens")
        self.strip_special_for_static = _require_strict_bool(
            strip_special_for_static, "strip_special_for_static"
        )
        self.do_lower_case = _require_strict_bool(do_lower_case, "do_lower_case")
        self.strip_accents = _require_strict_bool(strip_accents, "strip_accents")
        self.continuing_subword_prefix = str(continuing_subword_prefix)
        self.max_input_chars_per_word = _require_pos_int(max_input_chars_per_word, "max_input_chars_per_word")
        self.query_prefix = str(query_prefix)
        self.handle_chinese_chars = bool(handle_chinese_chars)

    @classmethod
    def open_fswp(cls, path_or_bytes: str | Path | bytes) -> WordPieceTokenizer:
        if isinstance(path_or_bytes, (str, Path)):
            p = Path(path_or_bytes)
            raw = _read_regular_file_nofollow(p)
            src = str(p)
        else:
            raw = bytes(path_or_bytes)
            src = "<bytes>"
        header, data = _read_sectioned_blob(
            raw,
            expected_magic=FSWP_V1_MAGIC,
            expected_schema_version=FSWP_V1_SCHEMA_VERSION,
            source=src,
        )
        if header.get("kind") != "wordpiece":
            raise ValueError(f"Unsupported FSWP0001 kind={header.get('kind')!r} in {src}")
        vs = _require_pos_int(header.get("vocabSize"), "vocabSize")
        _check_section_bytes(header, "vocab_offsets_u32", (vs + 1) * 4, src)
        if "vocab_utf8" not in header["sections"]:
            raise ValueError(f"Missing required section 'vocab_utf8' in {src}")
        cont_prefix = header.get("continuingSubwordPrefix", "##")
        query_prefix = header.get("queryPrefix", "")
        if not isinstance(cont_prefix, str):
            raise ValueError(f"Expected string for continuingSubwordPrefix, got {cont_prefix!r} in {src}")
        if not isinstance(query_prefix, str):
            raise ValueError(f"Expected string for queryPrefix, got {query_prefix!r} in {src}")
        offs = np.frombuffer(slice_section(header, data, "vocab_offsets_u32"), dtype="<u4")
        utf8_buf = slice_section(header, data, "vocab_utf8")
        vocab = unpack_wordpiece_vocab_sections(offs, utf8_buf)
        return cls(
            vocab,
            max_seq_len=_require_pos_int(header.get("maxSeqLen", 128), "maxSeqLen"),
            cls_token_id=_require_nonneg_int(header.get("clsTokenId", 101), "clsTokenId"),
            sep_token_id=_require_nonneg_int(header.get("sepTokenId", 102), "sepTokenId"),
            pad_token_id=_require_nonneg_int(header.get("padTokenId", 0), "padTokenId"),
            unk_token_id=_require_nonneg_int(header.get("unkTokenId", 100), "unkTokenId"),
            add_special_tokens=_require_strict_bool(header.get("addSpecialTokens", True), "addSpecialTokens"),
            strip_special_for_static=_require_strict_bool(
                header.get("stripSpecialForStatic", True), "stripSpecialForStatic"
            ),
            do_lower_case=_require_strict_bool(header.get("doLowerCase", True), "doLowerCase"),
            strip_accents=_require_strict_bool(header.get("stripAccents", True), "stripAccents"),
            continuing_subword_prefix=cont_prefix,
            max_input_chars_per_word=_require_pos_int(
                header.get("maxInputCharsPerWord", 100), "maxInputCharsPerWord"
            ),
            query_prefix=query_prefix,
        )

    @classmethod
    def from_fsq1(cls, header: Mapping[str, Any], raw: bytes) -> WordPieceTokenizer:
        tok = header.get("tokenizer")
        if not isinstance(tok, dict) or tok.get("kind") != "wordpiece":
            raise ValueError("FSQ1 does not declare a 'wordpiece' tokenizer")
        tvs = _require_pos_int(tok.get("vocabSize"), "tokenizer.vocabSize")
        off_sec = tok.get("vocabOffsetsSection")
        utf_sec = tok.get("vocabUtf8Section")
        if not isinstance(off_sec, str) or not off_sec or not isinstance(utf_sec, str) or not utf_sec:
            raise ValueError("FSQ1 wordpiece tokenizer does not embed vocab sections")
        _check_section_bytes(header, off_sec, (tvs + 1) * 4, "<fsq1>")
        if utf_sec not in header.get("sections", {}):
            raise ValueError(f"Missing required section {utf_sec!r} in <fsq1>")
        cont_prefix = tok.get("continuingSubwordPrefix", "##")
        query_prefix = tok.get("queryPrefix", "")
        if not isinstance(cont_prefix, str):
            raise ValueError(f"Expected string for tokenizer.continuingSubwordPrefix, got {cont_prefix!r}")
        if not isinstance(query_prefix, str):
            raise ValueError(f"Expected string for tokenizer.queryPrefix, got {query_prefix!r}")
        offs = np.frombuffer(slice_section(header, raw, off_sec), dtype="<u4")
        utf8_buf = slice_section(header, raw, utf_sec)
        vocab = unpack_wordpiece_vocab_sections(offs, utf8_buf)
        return cls(
            vocab,
            max_seq_len=_require_pos_int(tok.get("maxSeqLen", 128), "tokenizer.maxSeqLen"),
            cls_token_id=_require_nonneg_int(tok.get("clsTokenId", 101), "tokenizer.clsTokenId"),
            sep_token_id=_require_nonneg_int(tok.get("sepTokenId", 102), "tokenizer.sepTokenId"),
            pad_token_id=_require_nonneg_int(tok.get("padTokenId", 0), "tokenizer.padTokenId"),
            unk_token_id=_require_nonneg_int(tok.get("unkTokenId", 100), "tokenizer.unkTokenId"),
            add_special_tokens=_require_strict_bool(tok.get("addSpecialTokens", True), "tokenizer.addSpecialTokens"),
            strip_special_for_static=_require_strict_bool(
                tok.get("stripSpecialForStatic", True), "tokenizer.stripSpecialForStatic"
            ),
            do_lower_case=_require_strict_bool(tok.get("doLowerCase", True), "tokenizer.doLowerCase"),
            strip_accents=_require_strict_bool(tok.get("stripAccents", True), "tokenizer.stripAccents"),
            continuing_subword_prefix=cont_prefix,
            max_input_chars_per_word=_require_pos_int(
                tok.get("maxInputCharsPerWord", 100), "tokenizer.maxInputCharsPerWord"
            ),
            query_prefix=query_prefix,
        )

    def _normalize_and_pretokenize(self, text: str) -> list[str]:
        # 1. BertNormalizer: clean_text + handle_chinese_chars + lowercase + strip_accents
        cleaned: list[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control_char(ch):
                continue
            if _is_whitespace_char(ch):
                cleaned.append(" ")
            elif self.handle_chinese_chars and _is_chinese_char(ch):
                cleaned.append(" ")
                cleaned.append(ch)
                cleaned.append(" ")
            else:
                cleaned.append(ch)
        s = "".join(cleaned)
        if self.do_lower_case:
            s = s.lower()
        if self.strip_accents:
            s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")

        # 2. BertPreTokenizer: whitespace split + punctuation split
        out: list[str] = []
        for piece in s.split():
            buf: list[str] = []
            for ch in piece:
                if _is_punctuation_char(ch):
                    if buf:
                        out.append("".join(buf))
                        buf = []
                    out.append(ch)
                else:
                    buf.append(ch)
            if buf:
                out.append("".join(buf))
        return out

    def _wordpiece_word(self, word: str) -> list[int]:
        if len(word) > self.max_input_chars_per_word:
            return [self.unk_token_id]
        sub_ids: list[int] = []
        start = 0
        n = len(word)
        prefix = self.continuing_subword_prefix
        tok2id = self._tok2id
        while start < n:
            end = n
            found_id: int | None = None
            while start < end:
                substr = word[start:end] if start == 0 else (prefix + word[start:end])
                tid = tok2id.get(substr)
                if tid is not None:
                    found_id = tid
                    break
                end -= 1
            if found_id is None:
                return [self.unk_token_id]
            sub_ids.append(found_id)
            start = end
        return sub_ids

    def encode(
        self,
        text: str,
        *,
        max_seq_len: int | None = None,
        add_special_tokens: bool | None = None,
        add_query_prefix: bool = True,
    ) -> list[int]:
        """Tokenize text into WordPiece token IDs matching HuggingFace BERT/BGE."""
        raw_text = str(text or "")
        if add_query_prefix and self.query_prefix:
            raw_text = self.query_prefix + raw_text
        add_spec = self.add_special_tokens if add_special_tokens is None else bool(add_special_tokens)
        cap = self.max_seq_len if max_seq_len is None else _require_pos_int(max_seq_len, "max_seq_len")

        ids: list[int] = []
        for word in self._normalize_and_pretokenize(raw_text):
            ids.extend(self._wordpiece_word(word))

        if add_spec:
            if cap == 1:
                return [self.cls_token_id]
            inner_cap = max(0, cap - 2)
            return [self.cls_token_id, *ids[:inner_cap], self.sep_token_id]
        return ids[:cap]


# ---------------------------------------------------------------------------
# Block-64 Orthonormal Walsh-Hadamard (H_64 = H_64^T = H_64^-1) & Quantizers
# ---------------------------------------------------------------------------


def make_hadamard_64() -> np.ndarray:
    """Return the 64x64 orthonormal Sylvester Walsh-Hadamard matrix (FP32)."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 64:
        h = np.block([[h, h], [h, -h]])
    return (h * np.float32(1.0 / 8.0)).astype(np.float32)


H64_F32: np.ndarray = make_hadamard_64()


def hadamard64_f32(x: np.ndarray) -> np.ndarray:
    """Block-64 orthonormal Walsh-Hadamard transform along the last axis (`K % 64 == 0`)."""
    arr = np.asarray(x, dtype=np.float32)
    orig = arr.shape
    k = orig[-1]
    if k % 64 != 0:
        raise ValueError(f"hadamard64 requires last dim % 64 == 0, got {k}")
    y = arr.reshape(-1, k // 64, 64).copy()
    step = 1
    while step < 64:
        y = y.reshape(-1, k // 64, 64 // (2 * step), 2, step)
        a = y[..., 0, :].copy()
        b = y[..., 1, :]
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        step *= 2
    return (y.reshape(orig) * np.float32(1.0 / 8.0)).astype(np.float32)


def quantize_int8_pc(w: np.ndarray, *, hadamard: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-channel symmetric INT8 (`[-127, +127]`, never `-128`) + finite positive `<f2` scales."""
    wf = np.asarray(w, dtype=np.float32)
    if wf.ndim != 2:
        raise ValueError(f"quantize_int8_pc expects 2D array, got shape {wf.shape}")
    if not bool(np.all(np.isfinite(wf))):
        raise ValueError("quantize_int8_pc received non-finite weights")
    if hadamard:
        wf = hadamard64_f32(wf)
        if not bool(np.all(np.isfinite(wf))):
            raise ValueError("quantize_int8_pc Hadamard transform overflowed to non-finite")
    amax = np.max(np.abs(wf), axis=-1)
    max_f16 = np.float32(np.finfo(np.float16).max)
    raw_scale = np.maximum(amax / np.float32(127.0), np.float32(1e-8))
    if bool(np.any(raw_scale > max_f16)) or not bool(np.all(np.isfinite(raw_scale))):
        raise ValueError("quantize_int8_pc scale exceeds float16 max (65504.0)")
    s16 = raw_scale.astype("<f2")
    tiny_f16 = np.float16(np.finfo(np.float16).tiny)
    s16 = np.where(s16.astype(np.float32) == 0.0, tiny_f16, s16).astype("<f2")
    s32 = s16.astype(np.float32)[:, None]
    if not bool(np.all(np.isfinite(s32))):
        raise ValueError("quantize_int8_pc produced non-finite float16 scale")
    q = np.clip(np.rint(wf / s32), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q, dtype=np.int8), np.ascontiguousarray(s16, dtype="<f2")


def pack_int4_g64_split32(w: np.ndarray, *, hadamard: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-64 INT4 (`[-8, 7]` stored as `u4 = q + 8`) with `split32_pair` packing.

    For each 64-element group (32 bytes):
      `byte[j] = (u4[j] & 0x0F) | ((u4[j + 32] & 0x0F) << 4)` for `j in 0..31`.
    """
    wf = np.asarray(w, dtype=np.float32)
    if wf.ndim != 2 or wf.shape[1] % 64 != 0:
        raise ValueError(f"pack_int4_g64_split32 expects 2D array with cols % 64 == 0, got {wf.shape}")
    if not bool(np.all(np.isfinite(wf))):
        raise ValueError("pack_int4_g64_split32 received non-finite weights")
    if hadamard:
        wf = hadamard64_f32(wf)
        if not bool(np.all(np.isfinite(wf))):
            raise ValueError("pack_int4_g64_split32 Hadamard transform overflowed to non-finite")
    rows, cols = wf.shape
    ng = cols // 64
    g = wf.reshape(rows, ng, 64)
    amax = np.max(np.abs(g), axis=-1)
    max_f16 = np.float32(np.finfo(np.float16).max)
    raw_scale = np.maximum(amax / np.float32(7.5), np.float32(1e-8))
    if bool(np.any(raw_scale > max_f16)) or not bool(np.all(np.isfinite(raw_scale))):
        raise ValueError("pack_int4_g64_split32 scale exceeds float16 max (65504.0)")
    s16 = raw_scale.astype("<f2")
    tiny_f16 = np.float16(np.finfo(np.float16).tiny)
    s16 = np.where(s16.astype(np.float32) == 0.0, tiny_f16, s16).astype("<f2")
    s32 = s16.astype(np.float32)[:, :, None]
    if not bool(np.all(np.isfinite(s32))):
        raise ValueError("pack_int4_g64_split32 produced non-finite float16 scale")
    q_s4 = np.clip(np.rint(g / s32), -8.0, 7.0).astype(np.int8)
    u4 = (q_s4 + np.int8(8)).astype(np.uint8)
    lo = u4[:, :, :32]
    hi = u4[:, :, 32:]
    packed = (lo | (hi << np.uint8(4))).reshape(rows, cols // 2)
    return np.ascontiguousarray(packed, dtype=np.uint8), np.ascontiguousarray(s16, dtype="<f2")


def unpack_int4_g64_split32(
    packed: np.ndarray, scales_f16: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    """Exact FP32 dequantization of `split32_pair` INT4-g64 tensor in stored/rotated basis."""
    ng = cols // 64
    p = packed.reshape(rows, ng, 32)
    lo = (p & np.uint8(0x0F)).astype(np.int32) - 8
    hi = ((p >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int32) - 8
    q_s4 = np.concatenate([lo, hi], axis=-1).astype(np.float32)
    s32 = scales_f16.reshape(rows, ng, 1).astype(np.float32)
    return (q_s4 * s32).reshape(rows, cols).astype(np.float32)


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Ops & Cached `.fsq1` Query Encoder Engine
# ---------------------------------------------------------------------------


def l2_norm_f32(v: np.ndarray) -> np.ndarray:
    """Zero-norm-safe FP32 L2 normalization along the last axis."""
    v32 = np.asarray(v, dtype=np.float32)
    if v32.ndim == 1:
        n = float(np.sqrt(np.sum(v32 * v32, dtype=np.float32)))
        if n > 1e-12:
            return (v32 / np.float32(n)).astype(np.float32)
        return np.zeros_like(v32, dtype=np.float32)
    norms = np.sqrt(np.sum(v32 * v32, axis=-1, keepdims=True, dtype=np.float32))
    return np.where(norms > np.float32(1e-12), v32 / np.maximum(norms, np.float32(1e-12)), np.float32(0.0)).astype(
        np.float32
    )


def layernorm_f32(x: np.ndarray, w_f16: np.ndarray, b_f16: np.ndarray, eps: float) -> np.ndarray:
    w = w_f16.astype(np.float32)
    b = b_f16.astype(np.float32)
    mean = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(var + np.float32(eps))
    return (diff * inv * w + b).astype(np.float32)


def rmsnorm_f32(x: np.ndarray, w_f16: np.ndarray, eps: float) -> np.ndarray:
    w = w_f16.astype(np.float32)
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(ms + np.float32(eps))
    return (x * inv * w).astype(np.float32)


_INV_SQRT2: float = 1.0 / math.sqrt(2.0)


def gelu_exact_f32(x: np.ndarray) -> np.ndarray:
    """Exact `0.5 * x * (1 + erf(x / sqrt(2)))` rounded to FP32."""
    erf = math.erf
    inv_s2 = _INV_SQRT2
    flat = x.reshape(-1).astype(np.float64).tolist()
    out = np.fromiter(
        (0.5 * v * (1.0 + erf(v * inv_s2)) for v in flat),
        dtype=np.float32,
        count=len(flat),
    )
    return out.reshape(x.shape)


def silu_f32(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def apply_rope_neox_half(x: np.ndarray, theta: float) -> np.ndarray:
    """Apply NeoX half-split RoPE to `x` of shape `[S, num_heads, head_dim]`."""
    seq_len, _n_heads, head_dim = x.shape
    half = head_dim // 2
    idx = np.arange(half, dtype=np.float64)
    inv_freq = 1.0 / (theta ** (2.0 * idx / float(head_dim)))
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    angles = pos * inv_freq[None, :]
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]
    x0 = x[:, :, :half]
    x1 = x[:, :, half:]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return np.concatenate([y0, y1], axis=-1).astype(np.float32)


@dataclass
class _LoadedLinear:
    qmode: str
    rows: int
    cols: int
    hadamard: bool
    q_arr: np.ndarray
    s_arr: np.ndarray | None
    bias_f32: np.ndarray | None
    w_f32_cache: np.ndarray | None = None
    q_i32_cache: np.ndarray | None = None
    w_s4_cache: np.ndarray | None = None
    s32_cache: np.ndarray | None = None


class Fsq1QueryEncoder:
    """Pure-NumPy `.fsq1` query encoder supporting Tier-1 Transformer & Tier-0 StaRSE.

    Supports both exact FP32 dequantized forward AND exact simulated Safari-safe
    `wasm32-simd128` 15-bit `i16` (`i32x4_dot_i16x8`) forward pass.
    """

    def __init__(
        self,
        header: Mapping[str, Any],
        raw: bytes,
        *,
        tokenizer: WordPieceTokenizer | None = None,
    ) -> None:
        self.header: dict[str, Any] = dict(header)
        self._raw: bytes = raw
        self.model_kind: str = str(header["modelKind"])
        self.capabilities: tuple[str, ...] = tuple(header["capabilities"])
        self.output_dim: int = int(header["outputDim"])
        self.l2_normalize_output: bool = bool(header.get("l2NormalizeOutput", True))

        self._tokenizer: WordPieceTokenizer | None = tokenizer
        if self._tokenizer is None:
            tcfg = header.get("tokenizer")
            if isinstance(tcfg, dict) and tcfg.get("kind") == "wordpiece" and tcfg.get("vocabOffsetsSection"):
                self._tokenizer = WordPieceTokenizer.from_fsq1(header, raw)

        self._linears: dict[str, _LoadedLinear] = {}
        self._norms: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        self._pos_emb_f16: np.ndarray | None = None
        self._mean_gate_f32: np.ndarray | None = None
        self._vocab_remap: np.ndarray | None = None
        self._starse_signs_u8: np.ndarray | None = None
        self._starse_norms_f16: np.ndarray | None = None
        self._starse_remap: np.ndarray | None = None

        if "tier1" in self.capabilities:
            self._init_tier1()
        if "starse" in self.capabilities:
            self._init_starse()

    @classmethod
    def open(
        cls,
        path_or_bytes: str | Path | bytes | bytearray | memoryview,
        *,
        external_tokenizer_path: str | Path | None = None,
    ) -> Fsq1QueryEncoder:
        header, raw = read_fsq1_container(path_or_bytes)
        tok: WordPieceTokenizer | None = None
        if external_tokenizer_path is not None:
            tok = WordPieceTokenizer.open_fswp(external_tokenizer_path)
        return cls(header, raw, tokenizer=tok)

    @property
    def tokenizer(self) -> WordPieceTokenizer | None:
        return self._tokenizer

    def _init_tier1(self) -> None:
        cfg = self.header["transformer"]
        norm_type = str(cfg["normType"])
        hidden = int(cfg["hiddenDim"])
        if cfg.get("hasVocabRemap", False):
            self._vocab_remap = np.frombuffer(
                slice_section(self.header, self._raw, "vocab_remap_u32"), dtype="<u4"
            ).copy()
        if cfg["posType"] == "learned":
            self._pos_emb_f16 = (
                np.frombuffer(slice_section(self.header, self._raw, "pos_emb_f16"), dtype="<f2")
                .reshape(int(cfg["maxPos"]), hidden)
                .copy()
            )
        if cfg["poolMode"] == "cls_mean_gated":
            self._mean_gate_f32 = (
                np.frombuffer(slice_section(self.header, self._raw, "mean_gate_f16"), dtype="<f2")
                .astype(np.float32)
                .copy()
            )

        for tname, desc in self.header["tensors"].items():
            qmode = str(desc["quant"])
            rows, cols = int(desc["shape"][0]), int(desc["shape"][1])
            had = bool(desc.get("hadamard", False))
            data_b = slice_section(self.header, self._raw, desc["data"])
            if qmode == "int8":
                q_arr = np.frombuffer(data_b, dtype=np.int8).reshape(rows, cols).copy()
                s_arr = (
                    np.frombuffer(slice_section(self.header, self._raw, desc["scales"]), dtype="<f2")
                    .reshape(rows)
                    .copy()
                )
            elif qmode == "int4_g64":
                q_arr = np.frombuffer(data_b, dtype=np.uint8).reshape(rows, cols // 2).copy()
                s_arr = (
                    np.frombuffer(slice_section(self.header, self._raw, desc["scales"]), dtype="<f2")
                    .reshape(rows, cols // 64)
                    .copy()
                )
            else:
                q_arr = np.frombuffer(data_b, dtype="<f2").reshape(rows, cols).copy()
                s_arr = None
            bias_f32: np.ndarray | None = None
            if desc.get("bias") is not None:
                bias_f32 = (
                    np.frombuffer(slice_section(self.header, self._raw, desc["bias"]), dtype="<f2")
                    .reshape(rows)
                    .astype(np.float32)
                    .copy()
                )
            self._linears[tname] = _LoadedLinear(
                qmode=qmode,
                rows=rows,
                cols=cols,
                hadamard=had,
                q_arr=q_arr,
                s_arr=s_arr,
                bias_f32=bias_f32,
            )

        def _load_norm(prefix: str) -> None:
            w16 = np.frombuffer(slice_section(self.header, self._raw, f"{prefix}_w16"), dtype="<f2").copy()
            b16 = (
                np.frombuffer(slice_section(self.header, self._raw, f"{prefix}_b16"), dtype="<f2").copy()
                if norm_type == "layernorm"
                else None
            )
            self._norms[prefix] = (w16, b16)

        if "emb_ln_w16" in self.header["sections"]:
            _load_norm("emb_ln")
        for li in range(int(cfg["numLayers"])):
            _load_norm(f"layers.{li}.ln1")
            _load_norm(f"layers.{li}.ln2")
        if "final_ln_w16" in self.header["sections"]:
            _load_norm("final_ln")
        if cfg["headType"] == "residual_mlp":
            _load_norm("res_ln")

    def _init_starse(self) -> None:
        scfg = self.header["starse"]
        vs = int(scfg["vocabSize"])
        dim = int(scfg["dim"])
        self._starse_signs_u8 = (
            np.frombuffer(slice_section(self.header, self._raw, scfg["signsSection"]), dtype=np.uint8)
            .reshape(vs, dim // 8)
            .copy()
        )
        self._starse_norms_f16 = (
            np.frombuffer(slice_section(self.header, self._raw, scfg["normsSection"]), dtype="<f2")
            .reshape(vs)
            .copy()
        )
        if scfg.get("vocabRemapSection") is not None:
            self._starse_remap = np.frombuffer(
                slice_section(self.header, self._raw, str(scfg["vocabRemapSection"])), dtype="<u4"
            ).copy()

    def _apply_norm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        cfg = self.header["transformer"]
        w16, b16 = self._norms[prefix]
        eps = float(cfg["normEps"])
        if cfg["normType"] == "layernorm":
            assert b16 is not None
            return layernorm_f32(x, w16, b16, eps)
        return rmsnorm_f32(x, w16, eps)

    def _linear(self, x: np.ndarray, name: str, *, sim_wasm_i16_dot: bool) -> np.ndarray:
        lin = self._linears[name]
        x_in = hadamard64_f32(x) if lin.hadamard else np.asarray(x, dtype=np.float32)

        if not sim_wasm_i16_dot:
            if lin.w_f32_cache is None:
                if lin.qmode == "int8":
                    assert lin.s_arr is not None
                    lin.w_f32_cache = lin.q_arr.astype(np.float32) * lin.s_arr.astype(np.float32)[:, None]
                elif lin.qmode == "int4_g64":
                    assert lin.s_arr is not None
                    lin.w_f32_cache = unpack_int4_g64_split32(lin.q_arr, lin.s_arr, lin.rows, lin.cols)
                else:
                    lin.w_f32_cache = lin.q_arr.astype(np.float32)
            y = (x_in @ lin.w_f32_cache.T).astype(np.float32)
        else:
            seq_len = x_in.shape[0]
            if lin.qmode == "int8":
                assert lin.s_arr is not None
                if lin.q_i32_cache is None:
                    lin.q_i32_cache = lin.q_arr.astype(np.int32)
                    lin.s32_cache = lin.s_arr.astype(np.float32)
                assert lin.s32_cache is not None
                x_amax = np.max(np.abs(x_in), axis=-1, keepdims=True)
                x_scale = np.maximum(x_amax / np.float32(32767.0), np.float32(1e-12))
                x_i16 = np.clip(np.rint(x_in / x_scale), -32767.0, 32767.0).astype(np.int32)
                dots_i64 = np.zeros((seq_len, lin.rows), dtype=np.int64)
                for k0 in range(0, lin.cols, 256):
                    k1 = min(lin.cols, k0 + 256)
                    tile_i32 = x_i16[:, k0:k1] @ lin.q_i32_cache[:, k0:k1].T
                    dots_i64 += tile_i32.astype(np.int64)
                y = (dots_i64.astype(np.float32) * x_scale * lin.s32_cache[None, :]).astype(np.float32)
            elif lin.qmode == "int4_g64":
                assert lin.s_arr is not None
                ng = lin.cols // 64
                if lin.w_s4_cache is None:
                    p = lin.q_arr.reshape(lin.rows, ng, 32)
                    lo = (p & np.uint8(0x0F)).astype(np.int32) - 8
                    hi = ((p >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int32) - 8
                    lin.w_s4_cache = np.concatenate([lo, hi], axis=-1)
                    lin.s32_cache = lin.s_arr.astype(np.float32)
                assert lin.s32_cache is not None
                x_amax = np.max(np.abs(x_in), axis=-1, keepdims=True)
                x_scale = np.maximum(x_amax / np.float32(32767.0), np.float32(1e-12))
                x_i16 = (
                    np.clip(np.rint(x_in / x_scale), -32767.0, 32767.0)
                    .astype(np.int32)
                    .reshape(seq_len, ng, 64)
                )
                acc = np.zeros((seq_len, lin.rows), dtype=np.float32)
                for gi in range(ng):
                    g_dot = x_i16[:, gi, :] @ lin.w_s4_cache[:, gi, :].T
                    acc += g_dot.astype(np.float32) * (x_scale * lin.s32_cache[:, gi][None, :])
                y = acc.astype(np.float32)
            else:
                if lin.w_f32_cache is None:
                    lin.w_f32_cache = lin.q_arr.astype(np.float32)
                y = (x_in @ lin.w_f32_cache.T).astype(np.float32)

        if lin.bias_f32 is not None:
            y = (y + lin.bias_f32[None, :]).astype(np.float32)
        return y

    def encode_tier1_ids(
        self,
        token_ids: Sequence[int],
        *,
        sim_wasm_i16_dot: bool = False,
        return_checkpoints: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, list[float]]]:
        """Run Tier-1 Transformer forward pass on a single unpadded token-ID sequence."""
        if "tier1" not in self.capabilities:
            raise ValueError(f"FSQ1 model {self.model_kind!r} does not have 'tier1' capability")
        cfg = self.header["transformer"]
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.size == 0:
            z = np.zeros(self.output_dim, dtype=np.float32)
            return (z, {}) if return_checkpoints else z

        max_pos = int(cfg["maxPos"])
        if ids.size > max_pos:
            ids = ids[:max_pos]

        if self._vocab_remap is not None:
            unk_row = int(cfg.get("unkRow", 0))
            remap = self._vocab_remap
            ids = np.where(
                (ids >= 0) & (ids < remap.size),
                remap[np.clip(ids, 0, remap.size - 1)],
                unk_row,
            ).astype(np.int64)

        emb_lin = self._linears["word_emb"]
        ids_clamped = np.clip(ids, 0, emb_lin.rows - 1)
        if emb_lin.qmode == "int8":
            assert emb_lin.s_arr is not None
            emb = (
                emb_lin.q_arr[ids_clamped].astype(np.float32)
                * emb_lin.s_arr[ids_clamped].astype(np.float32)[:, None]
            )
            if emb_lin.hadamard:
                emb = hadamard64_f32(emb)
        elif emb_lin.qmode == "int4_g64":
            assert emb_lin.s_arr is not None
            emb = unpack_int4_g64_split32(
                emb_lin.q_arr[ids_clamped],
                emb_lin.s_arr[ids_clamped],
                int(ids_clamped.size),
                emb_lin.cols,
            )
            if emb_lin.hadamard:
                emb = hadamard64_f32(emb)
        else:
            emb = emb_lin.q_arr[ids_clamped].astype(np.float32)
            if emb_lin.hadamard:
                emb = hadamard64_f32(emb)

        if cfg.get("hasEmbProj", False):
            x = self._linear(emb, "emb_proj", sim_wasm_i16_dot=sim_wasm_i16_dot)
        else:
            x = emb

        seq_len = int(x.shape[0])
        pos_type = str(cfg["posType"])
        if pos_type == "learned":
            assert self._pos_emb_f16 is not None
            x = (x + self._pos_emb_f16[:seq_len].astype(np.float32)).astype(np.float32)

        if "emb_ln" in self._norms:
            x = self._apply_norm(x, "emb_ln")

        checkpoints: dict[str, list[float]] = {}
        if return_checkpoints:
            checkpoints["post_emb_tok0_first8"] = [round(float(v), 7) for v in x[0, :8].tolist()]

        num_layers = int(cfg["numLayers"])
        hidden = int(cfg["hiddenDim"])
        num_heads = int(cfg["numHeads"])
        head_dim = int(cfg["headDim"])
        norm_placement = str(cfg["normPlacement"])
        ffn_mode = str(cfg["ffnMode"])
        scale_attn = np.float32(1.0 / math.sqrt(float(head_dim)))

        for li in range(num_layers):
            lp = f"layers.{li}"
            attn_in = self._apply_norm(x, f"{lp}.ln1") if norm_placement == "pre" else x

            q = self._linear(attn_in, f"{lp}.q_proj", sim_wasm_i16_dot=sim_wasm_i16_dot).reshape(
                seq_len, num_heads, head_dim
            )
            k = self._linear(attn_in, f"{lp}.k_proj", sim_wasm_i16_dot=sim_wasm_i16_dot).reshape(
                seq_len, num_heads, head_dim
            )
            v = self._linear(attn_in, f"{lp}.v_proj", sim_wasm_i16_dot=sim_wasm_i16_dot).reshape(
                seq_len, num_heads, head_dim
            )
            if pos_type == "rope":
                theta = float(cfg["ropeTheta"])
                q = apply_rope_neox_half(q, theta)
                k = apply_rope_neox_half(k, theta)

            ctx = np.empty((seq_len, num_heads, head_dim), dtype=np.float32)
            for hi in range(num_heads):
                qh = q[:, hi, :]
                kh = k[:, hi, :]
                vh = v[:, hi, :]
                logits = (qh @ kh.T) * scale_attn
                m = np.max(logits, axis=-1, keepdims=True)
                ex = np.exp((logits - m).astype(np.float64))
                probs = (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)
                ctx[:, hi, :] = (probs @ vh).astype(np.float32)
            ctx_flat = ctx.reshape(seq_len, hidden)
            attn_out = self._linear(ctx_flat, f"{lp}.o_proj", sim_wasm_i16_dot=sim_wasm_i16_dot)

            if norm_placement == "pre":
                x = (x + attn_out).astype(np.float32)
                ffn_in = self._apply_norm(x, f"{lp}.ln2")
            else:
                x = self._apply_norm((x + attn_out).astype(np.float32), f"{lp}.ln1")
                ffn_in = x

            if ffn_mode == "gelu_4h":
                h_ffn = gelu_exact_f32(
                    self._linear(ffn_in, f"{lp}.fc1", sim_wasm_i16_dot=sim_wasm_i16_dot)
                )
                ffn_out = self._linear(h_ffn, f"{lp}.fc2", sim_wasm_i16_dot=sim_wasm_i16_dot)
            else:
                gate = silu_f32(
                    self._linear(ffn_in, f"{lp}.gate_proj", sim_wasm_i16_dot=sim_wasm_i16_dot)
                )
                up = self._linear(ffn_in, f"{lp}.up_proj", sim_wasm_i16_dot=sim_wasm_i16_dot)
                ffn_out = self._linear(
                    (gate * up).astype(np.float32),
                    f"{lp}.down_proj",
                    sim_wasm_i16_dot=sim_wasm_i16_dot,
                )

            if norm_placement == "pre":
                x = (x + ffn_out).astype(np.float32)
            else:
                x = self._apply_norm((x + ffn_out).astype(np.float32), f"{lp}.ln2")

            if return_checkpoints:
                checkpoints[f"post_layer{li}_tok0_first8"] = [round(float(val), 7) for val in x[0, :8].tolist()]

        if "final_ln" in self._norms:
            x = self._apply_norm(x, "final_ln")

        pool_mode = str(cfg["poolMode"])
        if pool_mode == "mean":
            pooled = np.mean(x, axis=0, dtype=np.float32)
        elif pool_mode == "cls":
            pooled = x[0].astype(np.float32, copy=True)
        else:  # cls_mean_gated
            assert self._mean_gate_f32 is not None
            cls_v = l2_norm_f32(x[0])
            mean_v = l2_norm_f32(np.mean(x, axis=0, dtype=np.float32))
            pooled = l2_norm_f32(cls_v + np.tanh(self._mean_gate_f32).astype(np.float32) * mean_v)

        if return_checkpoints:
            checkpoints["post_pool_first8"] = [round(float(val), 7) for val in pooled[:8].tolist()]

        p2d = pooled[None, :]
        head_type = str(cfg["headType"])
        if head_type == "none":
            out = pooled
        elif head_type == "linear":
            out = self._linear(p2d, "head_lin", sim_wasm_i16_dot=sim_wasm_i16_dot)[0]
        else:  # residual_mlp
            r1 = self._linear(p2d, "res_fc1", sim_wasm_i16_dot=sim_wasm_i16_dot)
            r1 = self._apply_norm(r1, "res_ln")
            r1 = gelu_exact_f32(r1)
            out = (
                self._linear(p2d, "head_lin", sim_wasm_i16_dot=sim_wasm_i16_dot)[0]
                + self._linear(r1, "res_fc2", sim_wasm_i16_dot=sim_wasm_i16_dot)[0]
            ).astype(np.float32)

        if self.l2_normalize_output:
            out = l2_norm_f32(out)
        out32 = out.astype(np.float32)
        return (out32, checkpoints) if return_checkpoints else out32

    def encode_starse_ids(self, token_ids: Sequence[int]) -> np.ndarray:
        """Run exact Tier-0 StaRSE 1-bit sign-coded forward pass."""
        if "starse" not in self.capabilities:
            raise ValueError(f"FSQ1 model {self.model_kind!r} does not have 'starse' capability")
        assert self._starse_signs_u8 is not None and self._starse_norms_f16 is not None
        scfg = self.header["starse"]
        vs = int(scfg["vocabSize"])
        dim = int(scfg["dim"])
        acc = np.zeros(dim, dtype=np.float32)
        for raw_tid in token_ids:
            tid = int(raw_tid)
            if self._starse_remap is not None:
                if tid < 0 or tid >= self._starse_remap.size:
                    continue
                tid = int(self._starse_remap[tid])
            if tid < 0 or tid >= vs:
                continue
            w = float(self._starse_norms_f16[tid])
            if w == 0.0:
                continue
            bits = np.unpackbits(self._starse_signs_u8[tid], bitorder="big")
            s = np.where(bits > 0, np.float32(1.0), np.float32(-1.0))
            acc += s * np.float32(w)
        if self.l2_normalize_output:
            return l2_norm_f32(acc)
        if bool(scfg.get("scaleInvSqrtDim", False)):
            acc = (acc * np.float32(1.0 / math.sqrt(float(dim)))).astype(np.float32)
        return acc

    def encode_ids(self, token_ids: Sequence[int], *, sim_wasm_i16_dot: bool = False) -> np.ndarray:
        """Dispatch to Tier-1 if available, otherwise Tier-0 StaRSE."""
        if "tier1" in self.capabilities:
            out = self.encode_tier1_ids(token_ids, sim_wasm_i16_dot=sim_wasm_i16_dot)
            assert isinstance(out, np.ndarray)
            return out
        if "starse" in self.capabilities:
            return self.encode_starse_ids(token_ids)
        raise ValueError(f"FSQ1 model {self.model_kind!r} has no dense encoder capability")

    def encode_batch_ids(
        self, token_ids_list: Sequence[Sequence[int]], *, sim_wasm_i16_dot: bool = False
    ) -> np.ndarray:
        if not token_ids_list:
            return np.zeros((0, self.output_dim), dtype=np.float32)
        return np.vstack([self.encode_ids(ids, sim_wasm_i16_dot=sim_wasm_i16_dot) for ids in token_ids_list])

    def tokenize(self, text: str, *, max_seq_len: int | None = None) -> list[int]:
        if self._tokenizer is None:
            raise ValueError("No embedded or external WordPiece tokenizer loaded on this Fsq1QueryEncoder")
        return self._tokenizer.encode(text, max_seq_len=max_seq_len)

    def encode_text(self, text: str, *, sim_wasm_i16_dot: bool = False, max_seq_len: int | None = None) -> np.ndarray:
        """Tokenize and encode a query string. Empty, whitespace, or control-char-only text returns exact zeros."""
        raw_text = str(text or "")
        if not raw_text.strip():
            return np.zeros(self.output_dim, dtype=np.float32)
        if self._tokenizer is None:
            raise ValueError("No embedded or external WordPiece tokenizer loaded on this Fsq1QueryEncoder")
        # Short-circuit control-char-only / zero-content queries (e.g., "\x00\x01\ufffd") before queryPrefix!
        if not self._tokenizer._normalize_and_pretokenize(raw_text):
            return np.zeros(self.output_dim, dtype=np.float32)

        if "tier1" not in self.capabilities and "starse" in self.capabilities:
            tcfg = self.header.get("tokenizer")
            strip_spec = (
                bool(tcfg["stripSpecialForStatic"])
                if isinstance(tcfg, dict) and "stripSpecialForStatic" in tcfg
                else self._tokenizer.strip_special_for_static
            )
            if strip_spec:
                ids = self._tokenizer.encode(raw_text, max_seq_len=max_seq_len, add_special_tokens=False)
                specials = {
                    self._tokenizer.cls_token_id,
                    self._tokenizer.sep_token_id,
                    self._tokenizer.pad_token_id,
                }
                ids = [tid for tid in ids if tid not in specials]
                if not ids:
                    return np.zeros(self.output_dim, dtype=np.float32)
            else:
                ids = self._tokenizer.encode(raw_text, max_seq_len=max_seq_len)
            return self.encode_starse_ids(ids)

        ids = self.tokenize(raw_text, max_seq_len=max_seq_len)
        return self.encode_ids(ids, sim_wasm_i16_dot=sim_wasm_i16_dot)

    def encode_texts(
        self, texts: Sequence[str], *, sim_wasm_i16_dot: bool = False, max_seq_len: int | None = None
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.output_dim), dtype=np.float32)
        return np.vstack(
            [self.encode_text(t, sim_wasm_i16_dot=sim_wasm_i16_dot, max_seq_len=max_seq_len) for t in texts]
        )

    def verify_simd_parity(self, token_ids_list: Sequence[Sequence[int]]) -> dict[str, float]:
        """Verify 15-bit `i16` SIMD simulation vs exact FP32 parity across token sequences."""
        worst_abs = 0.0
        worst_cos = 1.0
        for ids in token_ids_list:
            v_fp = self.encode_ids(ids, sim_wasm_i16_dot=False)
            v_sim = self.encode_ids(ids, sim_wasm_i16_dot=True)
            abs_d = float(np.max(np.abs(v_fp - v_sim))) if v_fp.size > 0 else 0.0
            n_fp = float(np.linalg.norm(v_fp))
            n_sim = float(np.linalg.norm(v_sim))
            cos = 1.0 if (n_fp <= 1e-12 and n_sim <= 1e-12) else float(np.dot(v_fp, v_sim) / max(n_fp * n_sim, 1e-12))
            worst_abs = max(worst_abs, abs_d)
            worst_cos = min(worst_cos, cos)
        return {
            "worst_max_abs_diff": worst_abs,
            "worst_cosine": worst_cos,
        }


def forward_tier1_from_fsq1(
    path_or_bytes: str | Path | bytes,
    token_ids: Sequence[int],
    *,
    sim_wasm_i16_dot: bool = False,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Convenience function matching `make_synthetic_fsq1.forward_tier1_from_fsq1` verbatim."""
    enc = Fsq1QueryEncoder.open(path_or_bytes)
    res = enc.encode_tier1_ids(token_ids, sim_wasm_i16_dot=sim_wasm_i16_dot, return_checkpoints=True)
    assert isinstance(res, tuple)
    return res


def forward_starse_from_fsq1(path_or_bytes: str | Path | bytes, token_ids: Sequence[int]) -> np.ndarray:
    """Convenience function matching `make_synthetic_fsq1.forward_starse_from_fsq1` verbatim."""
    enc = Fsq1QueryEncoder.open(path_or_bytes)
    return enc.encode_starse_ids(token_ids)


# ---------------------------------------------------------------------------
# Tier-1 Production `.fsq1` Exporter + Brotli-11 Measurement Helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fsq1ExportStats:
    """Summary returned by `export_tier1_fsq1`."""

    path: Path
    raw_bytes: int
    sha256: str
    section_breakdown_bytes: dict[str, int]
    br11_path: Path | None = None
    br11_bytes: int | None = None


def compress_brotli11(src_path: str | Path, dst_path: str | Path | None = None) -> tuple[Path, int] | None:
    """Compress a file with `brotli -q 11` if the CLI binary is available; returns `(dst, nbytes)` or `None`."""
    src = Path(src_path)
    dst = Path(dst_path) if dst_path is not None else Path(str(src) + ".br")
    if src.is_symlink():
        raise ValueError(f"Refusing to compress symlink source path: {src}")
    src_st = os.lstat(src)
    if not stat.S_ISREG(src_st.st_mode):
        raise ValueError(f"Refusing to compress non-regular source path: {src}")
    try:
        dst_st = os.lstat(dst)
    except FileNotFoundError:
        dst_st = None
    if dst_st is not None:
        if stat.S_ISLNK(dst_st.st_mode):
            raise ValueError(f"Refusing to write compressed output through symlink path: {dst}")
        if not stat.S_ISREG(dst_st.st_mode):
            raise ValueError(f"Refusing to write compressed output to non-regular path: {dst}")
    brotli_bin = shutil.which("brotli")
    if brotli_bin is None:
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([brotli_bin, "-q", "11", "-f", "-o", str(dst), str(src)], check=True)
    return dst, dst.stat().st_size


def _add_quant_tensor(
    sections: dict[str, bytes | np.ndarray],
    tensors_meta: dict[str, dict[str, Any]],
    name: str,
    w: np.ndarray,
    bias: np.ndarray | None,
    *,
    qmode: str,
    hadamard: bool,
) -> int:
    wf = np.asarray(w, dtype=np.float32)
    rows, cols = int(wf.shape[0]), int(wf.shape[1])
    eff_had = bool(hadamard and qmode == "int4_g64")
    added_bytes = 0
    if qmode == "int8":
        q_arr, s_arr = quantize_int8_pc(wf, hadamard=False)
        data_sec = f"{name}.q8"
        scale_sec: str | None = f"{name}.s16"
        sections[data_sec] = q_arr
        sections[scale_sec] = s_arr
        added_bytes += q_arr.nbytes + s_arr.nbytes
    elif qmode == "int4_g64":
        q_arr, s_arr = pack_int4_g64_split32(wf, hadamard=eff_had)
        data_sec = f"{name}.q4"
        scale_sec = f"{name}.s16"
        sections[data_sec] = q_arr
        sections[scale_sec] = s_arr
        added_bytes += q_arr.nbytes + s_arr.nbytes
    elif qmode == "f16":
        f16_arr = np.ascontiguousarray(wf, dtype="<f2")
        data_sec = f"{name}.f16"
        scale_sec = None
        sections[data_sec] = f16_arr
        added_bytes += f16_arr.nbytes
    else:
        raise ValueError(f"Unsupported qmode={qmode!r} for {name!r}")

    bias_sec: str | None = None
    if bias is not None:
        b16 = np.ascontiguousarray(bias, dtype="<f2")
        bias_sec = f"{name}.b16"
        sections[bias_sec] = b16
        added_bytes += b16.nbytes

    tensors_meta[name] = {
        "quant": qmode,
        "shape": [rows, cols],
        "hadamard": eff_had,
        "data": data_sec,
        "scales": scale_sec,
        "bias": bias_sec,
    }
    return added_bytes


def export_tier1_fsq1(
    weights: Mapping[str, np.ndarray],
    out_path: str | Path,
    *,
    model_id: str,
    num_layers: int,
    hidden_dim: int,
    embed_dim: int,
    vocab_size: int,
    num_heads: int,
    ffn_dim: int,
    output_dim: int = 256,
    ffn_mode: str = "gelu_4h",
    norm_type: str = "layernorm",
    norm_placement: str = "post",
    norm_eps: float = 1e-12,
    pos_type: str = "learned",
    max_pos: int = 128,
    rope_theta: float | None = None,
    rope_style: str | None = None,
    emb_quant: str = "int4_g64",
    body_quant: str = "int8",
    head_quant: str = "int8",
    rot_hadamard: bool = True,
    pool_mode: str = "cls_mean_gated",
    head_type: str = "residual_mlp",
    res_hidden_dim: int = 512,
    l2_normalize_output: bool = True,
    tokenizer_kind: str = "wordpiece",
    tokenizer_vocab_size: int | None = None,
    max_seq_len: int = 96,
    cls_token_id: int = 101,
    sep_token_id: int = 102,
    pad_token_id: int = 0,
    unk_token_id: int = 100,
    query_prefix: str = BGE_QUERY_PREFIX,
    wordpiece_vocab: Sequence[str] | None = None,
    external_tokenizer_file: str | None = None,
    external_tokenizer_sha256: str | None = None,
    vocab_remap_u32: np.ndarray | None = None,
    unk_row: int = 0,
    extra_metadata: Mapping[str, Any] | None = None,
    write_br11: bool = False,
) -> Fsq1ExportStats:
    """Export a trained Tier-1 query encoder weight dictionary directly into a verified `.fsq1` file.

    Expected `weights` keys (NumPy float32/float16 arrays):
      - `word_emb.weight`: `[vocab_size, embed_dim]`
      - `emb_proj.weight` (`[hidden_dim, embed_dim]`), optional `emb_proj.bias` (when `embed_dim != hidden_dim`)
      - `pos_emb.weight`: `[max_pos, hidden_dim]` (when `pos_type == "learned"`)
      - Optional `emb_ln.weight`, `emb_ln.bias`
      - Per layer `i in 0..num_layers-1`:
        - `layers.{i}.{q_proj,k_proj,v_proj,o_proj}.weight` (+ optional `.bias`)
        - `layers.{i}.ln1.weight` (+ `.bias` for `layernorm`)
        - `layers.{i}.{fc1,fc2}.weight` (for `gelu_4h`) OR `layers.{i}.{gate_proj,up_proj,down_proj}.weight` (for `swiglu_2_67h`)
        - `layers.{i}.ln2.weight` (+ `.bias` for `layernorm`)
      - Optional `final_ln.weight`, `final_ln.bias`
      - `mean_gate`: `[hidden_dim]` (when `pool_mode == "cls_mean_gated"`)
      - `head_lin.weight` (+ optional `.bias`) (when `head_type in {"linear", "residual_mlp"}`)
      - `res_fc1.weight`, `res_ln.weight` (+ `.bias`), `res_fc2.weight` (+ optional biases) (when `head_type == "residual_mlp"`)
    """
    sections: dict[str, bytes | np.ndarray] = {}
    tensors_meta: dict[str, dict[str, Any]] = {}
    breakdown = {"emb_bytes": 0, "body_bytes": 0, "head_bytes": 0, "norm_pos_bytes": 0, "vocab_bytes": 0}

    has_emb_proj = embed_dim != hidden_dim
    has_vocab_remap = vocab_remap_u32 is not None
    tok_vs = int(tokenizer_vocab_size) if tokenizer_vocab_size is not None else int(vocab_size)

    if has_vocab_remap:
        assert vocab_remap_u32 is not None
        remap = np.ascontiguousarray(vocab_remap_u32, dtype="<u4")
        sections["vocab_remap_u32"] = remap
        breakdown["emb_bytes"] += remap.nbytes

    breakdown["emb_bytes"] += _add_quant_tensor(
        sections,
        tensors_meta,
        "word_emb",
        weights["word_emb.weight"],
        None,
        qmode=emb_quant,
        hadamard=rot_hadamard and emb_quant == "int4_g64",
    )
    if has_emb_proj:
        breakdown["emb_bytes"] += _add_quant_tensor(
            sections,
            tensors_meta,
            "emb_proj",
            weights["emb_proj.weight"],
            weights.get("emb_proj.bias"),
            qmode=head_quant,
            hadamard=rot_hadamard and head_quant == "int4_g64",
        )

    if pos_type == "learned":
        pos_f16 = np.ascontiguousarray(weights["pos_emb.weight"][:max_pos], dtype="<f2")
        sections["pos_emb_f16"] = pos_f16
        breakdown["norm_pos_bytes"] += pos_f16.nbytes

    def _add_norm(prefix: str, key_prefix: str) -> None:
        w16 = np.ascontiguousarray(weights[f"{key_prefix}.weight"], dtype="<f2")
        sections[f"{prefix}_w16"] = w16
        breakdown["norm_pos_bytes"] += w16.nbytes
        if norm_type == "layernorm":
            b16 = np.ascontiguousarray(weights[f"{key_prefix}.bias"], dtype="<f2")
            sections[f"{prefix}_b16"] = b16
            breakdown["norm_pos_bytes"] += b16.nbytes

    if "emb_ln.weight" in weights:
        _add_norm("emb_ln", "emb_ln")

    for li in range(num_layers):
        lp = f"layers.{li}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            breakdown["body_bytes"] += _add_quant_tensor(
                sections,
                tensors_meta,
                f"{lp}.{proj}",
                weights[f"{lp}.{proj}.weight"],
                weights.get(f"{lp}.{proj}.bias"),
                qmode=body_quant,
                hadamard=rot_hadamard and body_quant == "int4_g64",
            )
        _add_norm(f"{lp}.ln1", f"{lp}.ln1")
        if ffn_mode == "gelu_4h":
            for fc in ("fc1", "fc2"):
                breakdown["body_bytes"] += _add_quant_tensor(
                    sections,
                    tensors_meta,
                    f"{lp}.{fc}",
                    weights[f"{lp}.{fc}.weight"],
                    weights.get(f"{lp}.{fc}.bias"),
                    qmode=body_quant,
                    hadamard=rot_hadamard and body_quant == "int4_g64",
                )
        else:
            for fc in ("gate_proj", "up_proj", "down_proj"):
                breakdown["body_bytes"] += _add_quant_tensor(
                    sections,
                    tensors_meta,
                    f"{lp}.{fc}",
                    weights[f"{lp}.{fc}.weight"],
                    weights.get(f"{lp}.{fc}.bias"),
                    qmode=body_quant,
                    hadamard=rot_hadamard and body_quant == "int4_g64",
                )
        _add_norm(f"{lp}.ln2", f"{lp}.ln2")

    if "final_ln.weight" in weights:
        _add_norm("final_ln", "final_ln")

    if pool_mode == "cls_mean_gated":
        mg = np.ascontiguousarray(weights["mean_gate"], dtype="<f2")
        sections["mean_gate_f16"] = mg
        breakdown["norm_pos_bytes"] += mg.nbytes

    if head_type in ("linear", "residual_mlp"):
        breakdown["head_bytes"] += _add_quant_tensor(
            sections,
            tensors_meta,
            "head_lin",
            weights["head_lin.weight"],
            weights.get("head_lin.bias"),
            qmode=head_quant,
            hadamard=rot_hadamard and head_quant == "int4_g64",
        )
    if head_type == "residual_mlp":
        breakdown["head_bytes"] += _add_quant_tensor(
            sections,
            tensors_meta,
            "res_fc1",
            weights["res_fc1.weight"],
            weights.get("res_fc1.bias"),
            qmode=body_quant,
            hadamard=rot_hadamard and body_quant == "int4_g64",
        )
        _add_norm("res_ln", "res_ln")
        breakdown["head_bytes"] += _add_quant_tensor(
            sections,
            tensors_meta,
            "res_fc2",
            weights["res_fc2.weight"],
            weights.get("res_fc2.bias"),
            qmode=head_quant,
            hadamard=rot_hadamard and head_quant == "int4_g64",
        )

    tok_desc: dict[str, Any] = {
        "kind": tokenizer_kind,
        "vocabSize": tok_vs,
        "maxSeqLen": int(max_seq_len),
        "clsTokenId": int(cls_token_id),
        "sepTokenId": int(sep_token_id),
        "padTokenId": int(pad_token_id),
        "unkTokenId": int(unk_token_id),
        "addSpecialTokens": True,
        "stripSpecialForStatic": True,
        "queryPrefix": str(query_prefix),
        "externalFile": external_tokenizer_file,
        "externalSha256": external_tokenizer_sha256,
    }
    if tokenizer_kind == "wordpiece":
        tok_desc["doLowerCase"] = True
        tok_desc["stripAccents"] = True
        tok_desc["continuingSubwordPrefix"] = "##"
        tok_desc["maxInputCharsPerWord"] = 100
        if wordpiece_vocab is not None:
            if len(wordpiece_vocab) != tok_vs:
                raise ValueError(f"wordpiece_vocab len {len(wordpiece_vocab)} != tokenizer_vocab_size {tok_vs}")
            offs, utf8_buf = pack_wordpiece_vocab_sections(wordpiece_vocab)
            sections["wp_vocab_offsets_u32"] = offs
            sections["wp_vocab_utf8"] = utf8_buf
            tok_desc["vocabOffsetsSection"] = "wp_vocab_offsets_u32"
            tok_desc["vocabUtf8Section"] = "wp_vocab_utf8"
            tok_desc["externalFile"] = None
            breakdown["vocab_bytes"] += offs.nbytes + len(utf8_buf)
    else:
        tok_desc["addPrefixSpace"] = True

    any_had = any(bool(d["hadamard"]) for d in tensors_meta.values())
    header: dict[str, Any] = {
        "schemaVersion": FSQ1_SCHEMA_VERSION,
        "modelKind": "tier1_transformer",
        "capabilities": ["tier1"],
        "modelId": str(model_id),
        "outputDim": int(output_dim),
        "l2NormalizeOutput": bool(l2_normalize_output),
        "tokenizer": tok_desc,
        "transformer": {
            "numLayers": int(num_layers),
            "hiddenDim": int(hidden_dim),
            "embedDim": int(embed_dim),
            "vocabSize": int(vocab_size),
            "tokenizerVocabSize": tok_vs,
            "numHeads": int(num_heads),
            "headDim": int(hidden_dim // num_heads),
            "ffnMode": str(ffn_mode),
            "ffnDim": int(ffn_dim),
            "normType": str(norm_type),
            "normPlacement": str(norm_placement),
            "normEps": float(norm_eps),
            "posType": str(pos_type),
            "maxPos": int(max_pos),
            "ropeTheta": float(rope_theta) if rope_theta is not None else None,
            "ropeStyle": str(rope_style) if rope_style is not None else None,
            "embQuant": str(emb_quant),
            "bodyQuant": str(body_quant),
            "headQuant": str(head_quant),
            "int4GroupSize": 64,
            "int4NibbleLayout": "split32_pair",
            "rotHadamard": bool(any_had),
            "poolMode": str(pool_mode),
            "headType": str(head_type),
            "resHiddenDim": int(res_hidden_dim) if head_type == "residual_mlp" else 0,
            "hasEmbProj": bool(has_emb_proj),
            "hasVocabRemap": bool(has_vocab_remap),
            "unkRow": int(unk_row),
        },
        "tensors": tensors_meta,
    }
    if extra_metadata:
        header["metadata"] = dict(extra_metadata)

    dest, raw_bytes, digest = write_fsq1_container(out_path, header, sections)
    br_path: Path | None = None
    br_bytes: int | None = None
    if write_br11:
        br_res = compress_brotli11(dest)
        if br_res is not None:
            br_path, br_bytes = br_res
    return Fsq1ExportStats(
        path=dest,
        raw_bytes=raw_bytes,
        sha256=digest,
        section_breakdown_bytes=breakdown,
        br11_path=br_path,
        br11_bytes=br_bytes,
    )


# ---------------------------------------------------------------------------
# Universal Query-PCA-256D (L2) Orthogonal Basis Helper (`FSPCA001`)
# ---------------------------------------------------------------------------


def fit_univ_query_pca_basis(train_queries: np.ndarray, out_dim: int = 256) -> np.ndarray:
    """Fit corpus-independent orthonormal `Univ Query-PCA-{out_dim}D` basis `[out_dim, in_dim]`.

    Uses uncentered second-moment eigendecomposition (`Q^T Q / N`) on L2-normalized teacher queries
    (zero eval doc/query leakage; avoids mean-centering collapse when L2-normalizing projected vectors).
    Deterministic sign convention: largest-magnitude coordinate in each row is positive.
    """
    raw_q = np.asarray(train_queries, dtype=np.float32)
    if raw_q.ndim != 2 or raw_q.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D train_queries, got shape {raw_q.shape}")
    if not bool(np.all(np.isfinite(raw_q))):
        raise ValueError("fit_univ_query_pca_basis received non-finite input vectors")
    q = l2_norm_f32(raw_q).astype(np.float64)
    in_dim = q.shape[1]
    od = _require_pos_int(out_dim, "out_dim")
    if od > in_dim:
        raise ValueError(f"out_dim={od} > in_dim={in_dim}")
    cov = (q.T @ q) / float(q.shape[0])
    _, vecs = np.linalg.eigh(cov)
    w = vecs[:, -od:][:, ::-1].T  # [out_dim, in_dim]
    # Canonicalize eigenvector sign for cross-platform bit determinism
    for r in range(od):
        idx = int(np.argmax(np.abs(w[r])))
        if w[r, idx] < 0.0:
            w[r] = -w[r]
    return np.ascontiguousarray(w, dtype=np.float32)


def project_univ_query_pca_l2(vecs: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project `vecs [..., in_dim]` through orthonormal `basis [out_dim, in_dim]` and L2-normalize."""
    v = np.asarray(vecs, dtype=np.float32)
    b = np.asarray(basis, dtype=np.float32)
    if b.ndim != 2 or v.shape[-1] != b.shape[1]:
        raise ValueError(f"Shape mismatch: vecs {v.shape} vs basis {b.shape}")
    return l2_norm_f32(v @ b.T)


def save_univ_pca_basis(
    basis: np.ndarray,
    out_path: str | Path,
    *,
    dtype: str = "f32",
    model_id: str = "univ-query-pca-256d-l2-v1",
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, int, str]:
    """Save `Univ Query-PCA-256D (L2)` orthonormal basis in a 64B-aligned `FSPCA001` binary container."""
    b = np.asarray(basis, dtype=np.float32)
    if b.ndim != 2:
        raise ValueError(f"Expected 2D basis matrix, got shape {b.shape}")
    if not bool(np.all(np.isfinite(b))):
        raise ValueError("save_univ_pca_basis received non-finite basis matrix")
    out_dim, in_dim = int(b.shape[0]), int(b.shape[1])
    if dtype not in ("f32", "f16"):
        raise ValueError(f"Unsupported basis dtype={dtype!r}; expected 'f32' or 'f16'")
    if dtype == "f16" and b.size > 0 and float(np.max(np.abs(b))) > float(np.finfo(np.float16).max):
        raise ValueError("save_univ_pca_basis f16 conversion overflowed to non-finite")
    arr = np.ascontiguousarray(b, dtype="<f4" if dtype == "f32" else "<f2")
    if not bool(np.all(np.isfinite(arr.astype(np.float32)))):
        raise ValueError(f"save_univ_pca_basis {dtype} conversion overflowed to non-finite")
    header: dict[str, Any] = {
        "schemaVersion": FSPCA_V1_SCHEMA_VERSION,
        "modelId": str(model_id),
        "inputDim": in_dim,
        "outputDim": out_dim,
        "dtype": dtype,
        "l2Normalize": True,
        "centered": False,
    }
    if metadata:
        header["metadata"] = dict(metadata)
    raw_bytes, _, digest = _write_sectioned_blob(FSPCA_V1_MAGIC, header, {"basis": arr})
    dest = _write_regular_file_nofollow(out_path, raw_bytes)
    return dest, len(raw_bytes), digest


def load_univ_pca_basis(path_or_bytes: str | Path | bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and validate a `FSPCA001` basis file back into a contiguous FP32 `[out_dim, in_dim]` matrix."""
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes)
        raw = _read_regular_file_nofollow(p)
        src = str(p)
    else:
        raw = bytes(path_or_bytes)
        src = "<bytes>"
    header, data = _read_sectioned_blob(
        raw,
        expected_magic=FSPCA_V1_MAGIC,
        expected_schema_version=FSPCA_V1_SCHEMA_VERSION,
        source=src,
    )
    in_dim = _require_pos_int(header.get("inputDim"), "inputDim")
    out_dim = _require_pos_int(header.get("outputDim"), "outputDim")
    if "l2Normalize" in header:
        _require_strict_bool(header["l2Normalize"], "l2Normalize")
    if "centered" in header:
        _require_strict_bool(header["centered"], "centered")
    dt_name = str(header.get("dtype", "f32"))
    if dt_name not in ("f32", "f16"):
        raise ValueError(f"Unsupported FSPCA001 dtype={dt_name!r} in {src}")
    dt = np.dtype("<f4" if dt_name == "f32" else "<f2")
    _check_section_bytes(header, "basis", out_dim * in_dim * dt.itemsize, src)
    arr = np.frombuffer(slice_section(header, data, "basis"), dtype=dt).reshape(out_dim, in_dim)
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"FSPCA001 basis contains non-finite values in {src}")
    return out, header


# ---------------------------------------------------------------------------
# Deterministic SAFE-QE Static LUT-max Exporter (`FSLUT001` + `.fsq1` tier0_lut_max)
# ---------------------------------------------------------------------------


def export_safe_qe_lut_max(
    expansions: Mapping[int, Sequence[tuple[int, float]]],
    *,
    vocab_size: int,
    num_docs: int,
    term_df: np.ndarray,
    out_fslut_path: str | Path,
    out_fsq1_path: str | Path | None = None,
    top_k_per_term: int = 4,
    max_df_ratio: float = 0.05,
    max_exp_terms: int = 8,
    w_orig: float = 0.70,
    model_id: str = "tier0-safe-qe-lut-max-v1",
    write_br11: bool = False,
) -> dict[str, Any]:
    """Export a deterministic SAFE-QE Static `LUT-max` table as `FSLUT001` (and optional `.fsq1`).

    Enforces ALL 5 `fs-qtsb` SAFE-QE guards (`agg == "max"` ONLY, vocab grounding,
    `0 < max_df_ratio <= 0.05`, `0 <= max_exp_terms <= 8`, `0.60 <= w_orig <= 1.0`).
    """
    vs = _require_pos_int(vocab_size, "vocab_size")
    nd = _require_nonneg_int(num_docs, "num_docs")
    tk = _require_pos_int(top_k_per_term, "top_k_per_term")
    mdf = _require_finite_float(max_df_ratio, "max_df_ratio")
    if mdf <= 0.0 or mdf > SAFE_QE_MAX_DF_RATIO:
        raise ValueError(f"SAFE-QE requires 0 < max_df_ratio <= {SAFE_QE_MAX_DF_RATIO}, got {mdf}")
    mexp = _require_nonneg_int(max_exp_terms, "max_exp_terms")
    if mexp > SAFE_QE_MAX_EXP_TERMS:
        raise ValueError(f"SAFE-QE requires max_exp_terms <= {SAFE_QE_MAX_EXP_TERMS}, got {mexp}")
    wo = _require_finite_float(w_orig, "w_orig")
    if wo < SAFE_QE_MIN_W_ORIG or wo > 1.0:
        raise ValueError(f"SAFE-QE requires {SAFE_QE_MIN_W_ORIG} <= w_orig <= 1.0, got {wo}")

    df_raw = np.asarray(term_df)
    if df_raw.shape != (vs,):
        raise ValueError(f"term_df shape {df_raw.shape} != ({vs},)")
    if df_raw.dtype == np.bool_ or not np.issubdtype(df_raw.dtype, np.integer):
        raise ValueError(f"term_df must have integer dtype, got {df_raw.dtype}")
    if df_raw.size > 0 and int(df_raw.min()) < 0:
        raise ValueError(f"term_df must be non-negative, got min={int(df_raw.min())}")
    if df_raw.size > 0 and int(df_raw.max()) > 0xFFFFFFFF:
        raise ValueError(f"term_df exceeds u32 max, got max={int(df_raw.max())}")
    df_arr = np.ascontiguousarray(df_raw, dtype="<u4")
    max_df_abs = (mdf * float(nd)) if nd > 0 else float("inf")

    # Build deterministic, DF-filtered, top-K pruned CSR arrays
    offsets = np.zeros(vs + 1, dtype="<u4")
    tids_list: list[int] = []
    wts_list: list[float] = []
    max_w = 0.0
    for src in range(vs):
        raw_rows = expansions.get(src)
        if raw_rows:
            dedup: dict[int, float] = {}
            for tid_raw, w_raw in raw_rows:
                if isinstance(tid_raw, (bool, np.bool_)) or not isinstance(tid_raw, (int, np.integer)):
                    continue
                tid = int(tid_raw)
                if tid < 0 or tid >= vs or tid == src:
                    continue
                df = int(df_arr[tid])
                if nd > 0 and (df <= 0 or float(df) > max_df_abs):
                    continue
                wf = float(w_raw)
                if wf > 0.0 and math.isfinite(wf):
                    prev = dedup.get(tid)
                    if prev is None or wf > prev:
                        dedup[tid] = wf
            top_rows = sorted(dedup.items(), key=lambda kv: (-kv[1], kv[0]))[:tk]
            for tid, wf in top_rows:
                tids_list.append(tid)
                wts_list.append(wf)
                if wf > max_w:
                    max_w = wf
        offsets[src + 1] = len(tids_list)

    weight_scale = (max_w / 255.0) if max_w > 0.0 else 1.0
    q_u8 = (
        np.clip(np.rint(np.asarray(wts_list, dtype=np.float64) / weight_scale), 1.0, 255.0).astype(np.uint8)
        if tids_list
        else np.empty(0, dtype=np.uint8)
    )
    use_u16 = vs <= 65535
    tid_bytes = 2 if use_u16 else 4
    lut_tids_arr = np.asarray(tids_list, dtype="<u2" if use_u16 else "<u4")

    lut_sections: dict[str, bytes | np.ndarray] = {
        "term_df_u32": df_arr,
        "lut_offsets_u32": offsets,
        "lut_tids": lut_tids_arr,
        "lut_weights_u8": q_u8,
    }
    fslut_header: dict[str, Any] = {
        "schemaVersion": FSLUT_V1_SCHEMA_VERSION,
        "vocabSize": vs,
        "numDocs": nd,
        "tidBytes": tid_bytes,
        "weightScale": float(weight_scale),
        "agg": "max",
        "maxDfRatio": mdf,
        "maxExpTerms": mexp,
        "wOrig": wo,
    }
    raw_fslut, _, fslut_sha = _write_sectioned_blob(FSLUT_V1_MAGIC, fslut_header, lut_sections)
    fslut_dest = _write_regular_file_nofollow(out_fslut_path, raw_fslut)

    result: dict[str, Any] = {
        "fslut_path": str(fslut_dest),
        "fslut_raw_bytes": len(raw_fslut),
        "fslut_sha256": fslut_sha,
        "vocab_size": vs,
        "num_docs": nd,
        "total_entries": len(tids_list),
        "active_src_terms": int(np.count_nonzero(np.diff(offsets.astype(np.int64)) > 0)),
        "top_k_per_term": tk,
        "agg": "max",
        "max_df_ratio": mdf,
        "max_exp_terms": mexp,
        "w_orig": wo,
    }
    if write_br11:
        br_res = compress_brotli11(fslut_dest)
        if br_res is not None:
            result["fslut_br11_path"] = str(br_res[0])
            result["fslut_br11_bytes"] = br_res[1]

    if out_fsq1_path is not None:
        fsq1_header: dict[str, Any] = {
            "schemaVersion": FSQ1_SCHEMA_VERSION,
            "modelKind": "tier0_lut_max",
            "capabilities": ["lut_max"],
            "modelId": str(model_id),
            "outputDim": 1,
            "l2NormalizeOutput": False,
            "lutMax": {
                "vocabSize": vs,
                "numDocs": nd,
                "tidBytes": tid_bytes,
                "weightScale": float(weight_scale),
                "agg": "max",
                "maxDfRatio": mdf,
                "maxExpTerms": mexp,
                "wOrig": wo,
            },
        }
        fsq1_sections: dict[str, bytes | np.ndarray] = {
            "lut_term_df_u32": df_arr,
            "lut_offsets_u32": offsets,
            "lut_tids": lut_tids_arr,
            "lut_weights_u8": q_u8,
        }
        fsq1_dest, fsq1_nb, fsq1_sha = write_fsq1_container(out_fsq1_path, fsq1_header, fsq1_sections)
        result["fsq1_path"] = str(fsq1_dest)
        result["fsq1_raw_bytes"] = fsq1_nb
        result["fsq1_sha256"] = fsq1_sha
        if write_br11:
            br_fsq1 = compress_brotli11(fsq1_dest)
            if br_fsq1 is not None:
                result["fsq1_br11_path"] = str(br_fsq1[0])
                result["fsq1_br11_bytes"] = br_fsq1[1]
    return result


def load_lut_max_from_fsq1(path_or_bytes: str | Path | bytes) -> Any:
    """Load and validate an embedded `lutMax` (`tier0_lut_max`) `.fsq1` container into `StaticLutExpander`."""
    from fast_search.sparse_v2 import StaticLutExpander  # lazy import

    header, raw = read_fsq1_container(path_or_bytes)
    if "lut_max" not in header.get("capabilities", []) or "lutMax" not in header:
        raise ValueError("FSQ1 container does not carry a 'lutMax' capability")
    lcfg = header["lutMax"]
    tid_dt = "<u2" if int(lcfg["tidBytes"]) == 2 else "<u4"
    return StaticLutExpander(
        vocab_size=int(lcfg["vocabSize"]),
        num_docs=int(lcfg["numDocs"]),
        term_df=np.frombuffer(slice_section(header, raw, "lut_term_df_u32"), dtype="<u4").copy(),
        lut_offsets=np.frombuffer(slice_section(header, raw, "lut_offsets_u32"), dtype="<u4").copy(),
        lut_tids=np.frombuffer(slice_section(header, raw, "lut_tids"), dtype=tid_dt).astype(np.uint32),
        lut_weights_u8=np.frombuffer(slice_section(header, raw, "lut_weights_u8"), dtype=np.uint8).copy(),
        weight_scale=float(lcfg["weightScale"]),
        agg=str(lcfg["agg"]),
        max_df_ratio=float(lcfg["maxDfRatio"]),
        max_exp_terms=int(lcfg["maxExpTerms"]),
        w_orig=float(lcfg["wOrig"]),
    )


# ---------------------------------------------------------------------------
# Lazy MLX GPU Training Helper (Zero Top-Level MLX Import!)
# ---------------------------------------------------------------------------


def extract_numpy_weights_from_mlx_student(model: Any) -> dict[str, np.ndarray]:
    """Convert a trained MLX Tier-1 query student module into a canonical NumPy weights dict."""
    from mlx.utils import tree_flatten  # lazy import

    out: dict[str, np.ndarray] = {}
    for k, v in tree_flatten(model.parameters()):
        arr = np.asarray(v, dtype=np.float32)
        if k == "word_emb_w":
            out["word_emb.weight"] = arr
        elif k == "pos_emb_w":
            out["pos_emb.weight"] = arr
        else:
            out[str(k)] = arr
    return out


def build_mlx_champion_student(
    *,
    vocab_size: int = 30522,
    num_layers: int = 4,
    hidden_dim: int = 384,
    embed_dim: int = 256,
    output_dim: int = 256,
    res_hidden_dim: int = 512,
    body_qmode: str = "int8",
    emb_qmode: str = "int4_g64",
    hadamard: bool = True,
    max_pos: int = 128,
) -> Any:
    """Construct the Wave 1C Champion MLX student (`4L H=384 INT8 body + E=256 Hadamard INT4-g64 emb`).

    Uses lazy MLX imports so importing `fast_shared.web_query_export` on CPU/Linux stays MLX-free.
    QAT fake-quantization rounds scales through FP16 to match `.fsq1` serialization exactly.
    """
    import mlx.core as mx  # lazy import
    import mlx.nn as nn  # lazy import

    h64_mx = mx.array(H64_F32, dtype=mx.float32)
    tiny_f16 = float(np.finfo(np.float16).tiny)

    def _had64_mx(x: mx.array) -> mx.array:
        orig = x.shape
        return mx.matmul(x.reshape(*orig[:-1], orig[-1] // 64, 64), h64_mx).reshape(orig)

    def _fq_int4_g64(w: mx.array, use_h: bool) -> mx.array:
        wr = _had64_mx(w) if use_h else w
        orig = wr.shape
        g = wr.reshape(*orig[:-1], orig[-1] // 64, 64)
        amax = mx.max(mx.abs(g), axis=-1, keepdims=True)
        s16 = mx.maximum(amax / 7.5, 1e-8).astype(mx.float16)
        scale = mx.maximum(s16.astype(mx.float32), tiny_f16)
        q = mx.clip(mx.round(g / scale), -8.0, 7.0)
        deq = (q * scale).reshape(orig)
        wr_q = mx.stop_gradient(deq - wr) + wr
        return _had64_mx(wr_q) if use_h else wr_q

    def _fq_int8_pc(w: mx.array) -> mx.array:
        amax = mx.max(mx.abs(w), axis=-1, keepdims=True)
        s16 = mx.maximum(amax / 127.0, 1e-8).astype(mx.float16)
        scale = mx.maximum(s16.astype(mx.float32), tiny_f16)
        q = mx.clip(mx.round(w / scale), -127.0, 127.0)
        deq = q * scale
        return mx.stop_gradient(deq - w) + w

    def _l2_mx(v: mx.array) -> mx.array:
        return v / mx.maximum(mx.sqrt(mx.sum(v * v, axis=-1, keepdims=True)), 1e-12)

    class _QatLinear(nn.Module):
        def __init__(self, in_d: int, out_d: int, qm: str, use_h: bool) -> None:
            super().__init__()
            self.in_dim = in_d
            self.out_dim = out_d
            self.qmode = qm
            self.hadamard = use_h and (in_d % 64 == 0)
            self.weight = mx.random.normal((out_d, in_d), dtype=mx.float32) * (1.0 / math.sqrt(in_d))
            self.bias = mx.zeros((out_d,), dtype=mx.float32)

        def eff_weight(self) -> mx.array:
            if self.qmode == "int4_g64" and self.in_dim % 64 == 0:
                return _fq_int4_g64(self.weight, self.hadamard)
            if self.qmode == "int8":
                return _fq_int8_pc(self.weight)
            return self.weight

        def __call__(self, x: mx.array) -> mx.array:
            w = self.eff_weight().astype(mx.bfloat16)
            b = self.bias.astype(mx.bfloat16)
            return mx.matmul(x, w.T) + b

    class _QatBertLayer(nn.Module):
        def __init__(self, hid: int, ffn: int, nh: int, qm: str, use_h: bool) -> None:
            super().__init__()
            self.hidden = hid
            self.num_heads = nh
            self.head_dim = hid // nh
            self.q_proj = _QatLinear(hid, hid, qm, use_h)
            self.k_proj = _QatLinear(hid, hid, qm, use_h)
            self.v_proj = _QatLinear(hid, hid, qm, use_h)
            self.o_proj = _QatLinear(hid, hid, qm, use_h)
            self.ln1 = nn.LayerNorm(hid, eps=1e-12)
            self.fc1 = _QatLinear(hid, ffn, qm, use_h)
            self.fc2 = _QatLinear(ffn, hid, qm, use_h)
            self.ln2 = nn.LayerNorm(hid, eps=1e-12)

        def __call__(self, x: mx.array, attn_bias: mx.array) -> mx.array:
            b, s, _ = x.shape
            q = self.q_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = self.k_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=1.0 / math.sqrt(self.head_dim), mask=attn_bias
            )
            attn = attn.transpose(0, 2, 1, 3).reshape(b, s, self.hidden)
            x = self.ln1((x + self.o_proj(attn)).astype(mx.float32)).astype(mx.bfloat16)
            h = nn.gelu(self.fc1(x))
            return self.ln2((x + self.fc2(h)).astype(mx.float32)).astype(mx.bfloat16)

    class _ChampionStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vocab_size = vocab_size
            self.num_layers = num_layers
            self.hidden = hidden_dim
            self.emb_dim = embed_dim
            self.out_dim = output_dim
            self.res_hidden = res_hidden_dim
            self.body_qmode = body_qmode
            self.emb_qmode = emb_qmode
            self.hadamard = hadamard
            self.max_pos = max_pos

            self.word_emb_w = mx.random.normal((vocab_size, embed_dim), dtype=mx.float32) * 0.02
            head_q = "int8" if body_qmode != "fp32" else "fp32"
            self.emb_proj = (
                _QatLinear(embed_dim, hidden_dim, head_q, False) if embed_dim != hidden_dim else None
            )
            self.pos_emb_w = mx.random.normal((max_pos, hidden_dim), dtype=mx.float32) * 0.02
            self.emb_ln = nn.LayerNorm(hidden_dim, eps=1e-12)
            n_heads = 12 if hidden_dim == 384 else max(1, hidden_dim // 32)
            self.layers = [
                _QatBertLayer(hidden_dim, hidden_dim * 4, n_heads, body_qmode, hadamard)
                for _ in range(num_layers)
            ]
            self.mean_gate = mx.zeros((hidden_dim,), dtype=mx.float32)
            self.head_lin = _QatLinear(hidden_dim, output_dim, head_q, False)
            self.res_fc1 = _QatLinear(hidden_dim, res_hidden_dim, body_qmode, hadamard)
            self.res_ln = nn.LayerNorm(res_hidden_dim, eps=1e-12)
            self.res_fc2 = _QatLinear(res_hidden_dim, output_dim, head_q, False)

        def set_qmode(self, b_q: str, e_q: str) -> None:
            self.body_qmode = b_q
            self.emb_qmode = e_q
            for layer in self.layers:
                for mod in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj, layer.fc1, layer.fc2):
                    mod.qmode = b_q
            self.res_fc1.qmode = b_q
            hq = "int8" if b_q != "fp32" else "fp32"
            self.head_lin.qmode = hq
            self.res_fc2.qmode = hq
            if self.emb_proj is not None:
                self.emb_proj.qmode = hq

        def _lookup_emb(self, ids: mx.array) -> mx.array:
            w_sub = mx.take(self.word_emb_w, ids, axis=0)
            if self.emb_qmode == "int4_g64" and self.emb_dim % 64 == 0:
                w_sub = _fq_int4_g64(w_sub, self.hadamard)
            elif self.emb_qmode == "int8":
                w_sub = _fq_int8_pc(w_sub)
            if self.emb_proj is not None:
                w_sub = self.emb_proj(w_sub.astype(mx.bfloat16)).astype(mx.float32)
            return w_sub

        def __call__(self, ids: mx.array, mask: mx.array) -> mx.array:
            s = ids.shape[1]
            pos = mx.arange(s, dtype=mx.int32)[None, :]
            x = self._lookup_emb(ids) + mx.take(self.pos_emb_w, pos, axis=0)
            x = self.emb_ln(x).astype(mx.bfloat16)
            attn_bias = mx.where(mask[:, None, None, :] > 0.5, 0.0, -1e4).astype(mx.bfloat16)
            for layer in self.layers:
                x = layer(x, attn_bias)
            hid = x.astype(mx.float32)
            cls_v = _l2_mx(hid[:, 0, :])
            m = mask[:, :, None]
            mean_v = _l2_mx(mx.sum(hid * m, axis=1) / mx.maximum(mx.sum(m, axis=1), 1.0))
            pooled = _l2_mx(cls_v + mx.tanh(self.mean_gate)[None, :] * mean_v)
            h = nn.gelu(self.res_ln(self.res_fc1(pooled.astype(mx.bfloat16)).astype(mx.float32)))
            return self.head_lin(pooled.astype(mx.bfloat16)).astype(mx.float32) + self.res_fc2(
                h.astype(mx.bfloat16)
            ).astype(mx.float32)

    return _ChampionStudent()


def warmstart_mlx_champion_from_npz(
    model: Any,
    student_best_npz: str | Path,
    *,
    layer_indices: Sequence[int] = (0, 3, 7, 11),
    pca_basis_256: np.ndarray | None = None,
) -> None:
    """Warm-start a 4L Champion MLX student from 12L `student_best.npz` (with exact PCA-256D head projection)."""
    npz_path = Path(student_best_npz)
    if npz_path.is_symlink():
        raise ValueError(f"Refusing to load symlink checkpoint path: {npz_path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(os.fspath(npz_path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP or npz_path.is_symlink():
            raise ValueError(f"Refusing to load symlink checkpoint path: {npz_path}") from exc
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Refusing to load non-regular checkpoint path: {npz_path}")
        import mlx.core as mx  # lazy import

        fp = os.fdopen(fd, "rb")
        fd = -1  # ownership transferred to fp
        with fp, np.load(fp) as raw:
            we = raw["word_emb.weight"].astype(np.float32)
            pe = raw["pos_emb.weight"][: model.pos_emb_w.shape[0]].astype(np.float32)
            tt0 = raw["tok_type0"].astype(np.float32)
            we_plus = we + tt0[None, :]

            if model.emb_dim == model.hidden:
                model.word_emb_w = mx.array(we_plus, dtype=mx.float32)
            else:
                u, s, vt = np.linalg.svd(we_plus, full_matrices=False)
                e_dim = int(model.emb_dim)
                sqrt_s = np.sqrt(s[:e_dim])
                model.word_emb_w = mx.array((u[:, :e_dim] * sqrt_s[None, :]).astype(np.float32))
                assert model.emb_proj is not None
                model.emb_proj.weight = mx.array((sqrt_s[:, None] * vt[:e_dim, :]).T.astype(np.float32))
                model.emb_proj.bias = mx.zeros((model.hidden,), dtype=mx.float32)

            model.pos_emb_w = mx.array(pe, dtype=mx.float32)
            model.emb_ln.weight = mx.array(raw["emb_ln.weight"].astype(np.float32))
            model.emb_ln.bias = mx.array(raw["emb_ln.bias"].astype(np.float32))

            for dst_i, src_i in enumerate(layer_indices):
                ly = model.layers[dst_i]
                p = f"layers.{src_i}."
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"):
                    getattr(ly, attr).weight = mx.array(raw[f"{p}{attr}.weight"].astype(np.float32))
                    getattr(ly, attr).bias = mx.array(raw[f"{p}{attr}.bias"].astype(np.float32))
                for attr in ("ln1", "ln2"):
                    getattr(ly, attr).weight = mx.array(raw[f"{p}{attr}.weight"].astype(np.float32))
                    getattr(ly, attr).bias = mx.array(raw[f"{p}{attr}.bias"].astype(np.float32))

            model.mean_gate = mx.array(raw["mean_gate"].astype(np.float32))
            head_w = raw["head_lin.weight"].astype(np.float32)
            head_b = raw["head_lin.bias"].astype(np.float32)
            if model.out_dim == head_w.shape[0]:
                model.head_lin.weight = mx.array(head_w)
                model.head_lin.bias = mx.array(head_b)
            elif pca_basis_256 is not None and pca_basis_256.shape == (model.out_dim, head_w.shape[0]):
                b_f32 = np.asarray(pca_basis_256, dtype=np.float32)
                model.head_lin.weight = mx.array((b_f32 @ head_w).astype(np.float32))
                model.head_lin.bias = mx.array((b_f32 @ head_b).astype(np.float32))

            model.res_fc2.weight = mx.zeros_like(model.res_fc2.weight)
            model.res_fc2.bias = mx.zeros_like(model.res_fc2.bias)
    finally:
        if fd >= 0:
            os.close(fd)
    mx.eval(model.parameters())


__all__ = [
    "ALIGN_64",
    "BGE_QUERY_PREFIX",
    "FSLUT_V1_MAGIC",
    "FSLUT_V1_SCHEMA_VERSION",
    "FSPCA_V1_MAGIC",
    "FSPCA_V1_SCHEMA_VERSION",
    "FSQ1_MAGIC",
    "FSQ1_SCHEMA_VERSION",
    "FSWP_V1_MAGIC",
    "FSWP_V1_SCHEMA_VERSION",
    "Fsq1ExportStats",
    "Fsq1QueryEncoder",
    "H64_F32",
    "SAFE_QE_MAX_DF_RATIO",
    "SAFE_QE_MAX_EXP_TERMS",
    "SAFE_QE_MIN_W_ORIG",
    "WordPieceTokenizer",
    "align64",
    "apply_rope_neox_half",
    "build_mlx_champion_student",
    "compress_brotli11",
    "export_safe_qe_lut_max",
    "export_tier1_fsq1",
    "extract_numpy_weights_from_mlx_student",
    "fit_univ_query_pca_basis",
    "forward_starse_from_fsq1",
    "forward_tier1_from_fsq1",
    "gelu_exact_f32",
    "hadamard64_f32",
    "l2_norm_f32",
    "layernorm_f32",
    "load_lut_max_from_fsq1",
    "load_univ_pca_basis",
    "load_wordpiece_vocab",
    "make_hadamard_64",
    "pack_fswp0001",
    "pack_int4_g64_split32",
    "pack_wordpiece_vocab_sections",
    "project_univ_query_pca_l2",
    "quantize_int8_pc",
    "read_fsq1_container",
    "rmsnorm_f32",
    "save_univ_pca_basis",
    "silu_f32",
    "slice_section",
    "unpack_int4_g64_split32",
    "unpack_wordpiece_vocab_sections",
    "warmstart_mlx_champion_from_npz",
    "write_fsq1_container",
]
