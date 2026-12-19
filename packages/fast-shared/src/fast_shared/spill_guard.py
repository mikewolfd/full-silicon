"""Pure-CPU Apple Silicon AGX Mach-O stack-spill & ``const device`` address-space guard.

Compiles Metal Shading Language (MSL) kernels via macOS's built-in ``Metal.framework``
(``MTLCreateSystemDefaultDevice`` + ``MTLComputePipelineState`` + ``MTLBinaryArchive``)
strictly on CPU with ZERO GPU command buffers and ZERO GPU lock acquisition.

For each kernel variant, ``fast-spill-guard`` performs a triple check:
  1. **Mach-O Field-14 Stack-Spill Audit (``device`` buffer harness):** Serializes the
     compiled AGX binary archive and parses ``__GPU_METADATA,__compute`` FlatBuffer
     ``field 14`` (exact per-thread stack spill bytes, 16 B aligned; calibrated against
     ``0 B``, ``1040 B``, and ``2064 B`` controls) plus ``staticThreadgroupMemoryLength``
     and ``maxTotalThreadsPerThreadgroup``.
  2. **``const device`` Constant-Buffer Guard (``constant`` buffer harness):** Re-compiles
     the front-end with read-only input buffers qualified as ``const constant T*`` —
     matching MLX's ``<= 4 KiB`` constant-buffer promotion — to catch latent address-space
     compile crashes (such as binding a ``const constant`` input to ``const device T*``).
  3. **Compiled AIR Precision Audit (atoms-style):** Decodes the embedded
     ``__TEXT,__metallib`` LLVM AIR bitcode in the serialized binary archive in pure Python
     to report the actual compiled ``mathMode`` (``fast`` / ``relaxed`` / ``safe``),
     ``air.compile.*`` flags, LLVM ``FastMathFlags`` (``contract``, ``reassoc``, ``nnan``,
     ``ninf``, ``nsz``, ``arcp``, ``afn``), implicit ``llvm.fmuladd`` contraction, and
     source ``#pragma clang fp`` directives per kernel.

IMPORTANT: This module MUST NOT import ``mlx`` at module import time; ``mlx.core`` is
imported lazily only inside repo kernel discovery/capture routines.
"""

from __future__ import annotations

import ast
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
from dataclasses import dataclass, field
import gc
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import platform
import re
import struct
import sys
import tempfile
import threading
import types
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Constants & Metal SDK Enumerations
# ---------------------------------------------------------------------------

_MTL_GPU_FAMILY_APPLE7 = 1007
_MTL_GPU_FAMILY_APPLE8 = 1008
_MTL_GPU_FAMILY_APPLE9 = 1009
_MTL_GPU_FAMILY_APPLE10 = 1010
_MTL_GPU_FAMILY_METAL3 = 5001
_MTL_GPU_FAMILY_METAL4 = 5002

_MTL_LANG_VERSION_4_0 = (4 << 16) + 0

_MTL_MATH_MODE: dict[str, int] = {
    "safe": 0,      # MTLMathModeSafe
    "relaxed": 1,   # MTLMathModeRelaxed
    "fast": 2,      # MTLMathModeFast
}

# LLVM Bitcode FastMathFlags bit definitions (BitcodeReader / LLVMBitCodes)
_LLVM_FMF_UNSAFE_ALGEBRA = 0x01
_LLVM_FMF_NO_NANS = 0x02
_LLVM_FMF_NO_INFS = 0x04
_LLVM_FMF_NO_SIGNED_ZEROS = 0x08
_LLVM_FMF_ALLOW_RECIPROCAL = 0x10
_LLVM_FMF_ALLOW_CONTRACT = 0x20
_LLVM_FMF_APPROX_FUNC = 0x40
_LLVM_FMF_ALLOW_REASSOC = 0x80
# High FP-exclusive FMF bits (>= 0x10) cannot collide with integer nuw/nsw (0x01/0x02)
# or LLVM BinaryOpcodes (0..12) on forward-referenced BINOP records.
_LLVM_FMF_FP_EXCLUSIVE_MASK = 0xF0
_LLVM_FP_BINOP_OPCODES = frozenset({0, 1, 2, 4, 6})  # FAdd, FSub, FMul, FDiv, FRem
_LLVM_CALL_FMF_BIT = 1 << 17  # CALL_FMF bit in FUNC_CODE_INST_CALL ccinfo
_LLVM_MAX_BLOCK_DEPTH = 16
VALID_PRECISION_CONTRACTS: frozenset[str] = frozenset({
    "strict_ieee",
    "no_fast_fmax",
    "no_fast_fmin",
    "no_fast_clamp",
    "no_fast_exp",
    "no_reassoc",
    "no_fp16_transcendental",
    "no_fast_tanh",
})
DEFAULT_REPO_PRECISION_CONTRACTS: tuple[str, ...] = ("no_fast_tanh",)
_ACT_SAFE_CONTRACTS: tuple[str, ...] = ("no_fast_exp", "no_fast_fmin", "no_fast_fmax", "no_fast_clamp")
_ACT_GEGLU_CONTRACTS: tuple[str, ...] = ("no_fast_exp", "no_fast_fmin", "no_fast_fmax", "no_fast_clamp", "no_fast_tanh")
_TRANSCENDENTAL_STEM_STR = (
    r"(?:exp2?|exp10|log2?|log10|sinpi|sincos|sinh?|cospi|cosh?|tanpi|tanh?"
    r"|asinh?|acosh?|atan2|atanh?|pow[rn]?|rsqrt|sqrt|erfc?)"
)
# Exact symbol patterns (applied to isolated names decoded from MODULE_CODE_FUNCTION + STRTAB)
_SYM_IMPLICIT_FMULADD_RE = re.compile(r"^llvm\.fmuladd(?:\.|$)")
_SYM_EXPLICIT_FMA_RE = re.compile(r"^(?:air\.(?:fast_)?fma|llvm\.fma)(?:\.|$)")
_SYM_FAST_FMAX_RE = re.compile(r"^(?:air\.(?:fast_fmax3?|fmaxnm)|llvm\.maxnum)(?:\.|$)")
_SYM_FAST_FMIN_RE = re.compile(r"^(?:air\.(?:fast_fmin3?|fminnm)|llvm\.minnum)(?:\.|$)")
_SYM_FAST_TANH_RE = re.compile(r"^air\.fast_tanh(?:\.|$)")
_SYM_FAST_EXP_RE = re.compile(r"^air\.fast_exp(?:2|10)?(?:\.|$)")
_SYM_FAST_CLAMP_RE = re.compile(r"^air\.fast_clamp(?:\.|$)")
_SYM_FAST_TRANSCENDENTAL_RE = re.compile(rf"^air\.fast_{_TRANSCENDENTAL_STEM_STR}(?:\.|$)")
_SYM_FP16_TRANSCENDENTAL_RE = re.compile(
    rf"^(?:air\.(?:fast_)?|llvm\.){_TRANSCENDENTAL_STEM_STR}\.(?:v\d+)?f16(?:\.|$)"
)
# Boundary-aware raw STRTAB fallback patterns (used only when MODULE_CODE_FUNCTION is absent,
# e.g. synthetic STRTAB-only bitcode streams in unit tests).
_STRTAB_IMPLICIT_FMULADD_RE = re.compile(rb"llvm\.fmuladd(?=\.[A-Za-z0-9_]|[^A-Za-z0-9_]|$)")
_STRTAB_EXPLICIT_FMA_RE = re.compile(rb"(?:air\.(?:fast_)?fma|llvm\.fma)(?=\.[A-Za-z0-9_]|[^A-Za-z0-9_]|$)")
_STRTAB_FAST_FMAX_RE = re.compile(
    rb"(?:air\.(?:fast_fmax3?|fmaxnm)|llvm\.maxnum)"
    rb"(?:\.(?:v\d+)?(?:bf16|f16|f32|f64)|(?=\.[A-Za-z0-9_]|[^A-Za-z0-9_]|$))"
)
_STRTAB_FAST_FMIN_RE = re.compile(
    rb"(?:air\.(?:fast_fmin3?|fminnm)|llvm\.minnum)"
    rb"(?:\.(?:v\d+)?(?:bf16|f16|f32|f64)|(?=\.[A-Za-z0-9_]|[^A-Za-z0-9_]|$))"
)
_STRTAB_FAST_TANH_RE = re.compile(
    rb"air\.fast_tanh"
    rb"(?:\.(?:v\d+)?(?:bf16|f16|f32|f64)|(?=\.[A-Za-z0-9_]|[^A-Za-z0-9_]|$))"
)
_STRTAB_FAST_EXP_RE = re.compile(
    rb"air\.fast_exp(?:2|10)?"
    rb"(?:\.(?:v\d+)?(?:bf16|f16|f32|f64)|(?=\.[A-Za-z0-9_]|[^A-Za-z0-9_]|$))"
)
_STRTAB_FAST_CLAMP_RE = re.compile(
    rb"air\.fast_clamp"
    rb"(?:\.(?:v\d+)?(?:bf16|f16|f32|f64)|(?=\.[A-Za-z0-9_]|[^A-Za-z0-9_]|$))"
)
_STRTAB_FAST_TRANSCENDENTAL_RE = re.compile(
    rb"air\.fast_" + _TRANSCENDENTAL_STEM_STR.encode("ascii") + rb"(?=\.[A-Za-z0-9_]|[^A-Za-z0-9_]|$)"
)
_STRTAB_FP16_TRANSCENDENTAL_RE = re.compile(
    rb"(?:air\.(?:fast_)?|llvm\.)" + _TRANSCENDENTAL_STEM_STR.encode("ascii") + rb"\.(?:v\d+)?f16"
)
_AIR_FAST_TRANSCENDENTAL_RE = _STRTAB_FAST_TRANSCENDENTAL_RE
# Exact Kahan log1p (Goldberg 1991 Thm. 4 / Higham §1.14.1):
# avoids Barron collapse (`log(1 + x) == 0` for `|x| < 2^-24`), guards huge/`+inf` (`u == x`),
# and uses `metal::precise::log` so compiled AIR emits `air.log.f32`, never `air.fast_log.f32`.
# Note: Callers relying on Kahan cancellation preservation MUST compile under `MTLMathModeSafe`
# with `#pragma clang fp contract(off) reassociate(off)` so fast-math reassociation cannot
# collapse `(1.0f + x) - 1.0f` back to `x`.
KAHAN_LOG1P_MSL = """\
inline float log1p(float x) {
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    if (u == x) return metal::precise::log(u);
    return metal::precise::log(u) * (x / (u - 1.0f));
}
"""
_MSL_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_MSL_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_MSL_CLANG_FP_PRAGMA_LINE_RE = re.compile(r"^\s*#\s*pragma\s+clang\s+fp\b([^\n]*)", re.MULTILINE)
_MSL_CLANG_FP_CLAUSE_RE = re.compile(
    r"\b(contract|reassociate|exceptions)\s*\(\s*(on|off|fast|ignore|maytrap|strict)\s*\)"
)
_MSL_STDC_FP_CONTRACT_RE = re.compile(
    r"^\s*#\s*pragma\s+STDC\s+FP_CONTRACT\s+(ON|OFF|DEFAULT)\b",
    re.MULTILINE,
)

_GPU_GEN_ORDER: dict[str, int] = {
    "apple7": 7,
    "apple8": 8,
    "apple9": 9,
    "apple10": 10,
    "apple11": 11,
}

_TYPE_TEMPLATE_KEYS = frozenset({
    "T",
    "T_D",
    "T_Y",
    "T_X",
    "T_G",
    "InT",
    "OutT",
    "StateT",
    "StT",
    "StInT",
    "StOutT",
    "WeightT",
    "WgtT",
    "WT",
    "ScaleT",
    "AccT",
    "ACT",
    "IT",
    "OT",
    "DType",
    "ScalarT",
})

_BUILTIN_ATTRS: tuple[tuple[str, str, str], ...] = (
    ("thread_position_in_grid", "uint3", "thread_position_in_grid"),
    ("threadgroup_position_in_grid", "uint3", "threadgroup_position_in_grid"),
    ("thread_position_in_threadgroup", "uint3", "thread_position_in_threadgroup"),
    ("threads_per_threadgroup", "uint3", "threads_per_threadgroup"),
    ("threadgroups_per_grid", "uint3", "threadgroups_per_grid"),
    ("grid_size", "uint3", "threads_per_grid"),
    ("thread_index_in_simdgroup", "uint", "thread_index_in_simdgroup"),
    ("simdgroup_index_in_threadgroup", "uint", "simdgroup_index_in_threadgroup"),
    ("thread_index_in_threadgroup", "uint", "thread_index_in_threadgroup"),
    ("simdgroups_per_threadgroup", "uint", "simdgroups_per_threadgroup"),
)

# Synthetic calibrated positive/negative MSL controls (zero external dependencies)
SYNTHETIC_ZERO_SPILL_MSL = """\
#include <metal_stdlib>
using namespace metal;
kernel void ctrl_zero_spill(
    const device float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    out[tid] = a[tid] * 2.0f + 1.0f;
}
"""

SYNTHETIC_SPILL_1K_MSL = """\
#include <metal_stdlib>
using namespace metal;
kernel void ctrl_spill_1k(
    const device float* a [[buffer(0)]],
    const device int* idx [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    float buf[256];
    for (int i = 0; i < 256; ++i) {
        buf[i] = a[tid + i] * float(i + 1);
    }
    int k = idx[tid] & 255;
    float s = 0.0f;
    for (int i = 0; i < 64; ++i) {
        s += buf[(k + i * 7) & 255];
    }
    out[tid] = s;
}
"""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HostMetalInfo:
    """Host Apple Silicon Metal compiler metadata (queried purely via Metal.framework)."""

    available: bool
    device_name: str
    gpu_generation: str
    macos_version: str
    supports_metal4: bool
    supports_apple10_nax: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "device_name": self.device_name,
            "gpu_generation": self.gpu_generation,
            "macos_version": self.macos_version,
            "supports_metal4": self.supports_metal4,
            "supports_apple10_nax": self.supports_apple10_nax,
        }


@dataclass(frozen=True)
class AgxBinaryMetadata:
    """Parsed Apple AGX Mach-O binary archive metadata."""

    stack_spill_bytes: int | None
    text_bytes: int | None
    macho_count: int
    archive_bytes: int
    inner_fields: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class AirPrecisionMetadata:
    """Parsed Apple AIR LLVM bitcode ``mathMode``, FP-contraction, and reassociation audit.

    ``BINOP`` FastMathFlags are disambiguated from integer ``nuw``/``nsw``/``exact`` flags
    (``0x01``/``0x02``) and forward-reference ``BinaryOpcodes`` (``0..12``) by requiring at
    least one FP-exclusive high bit in ``_LLVM_FMF_FP_EXCLUSIVE_MASK`` (``0xF0``: ``arcp``,
    ``contract``, ``afn``, ``reassoc``); function-level FP attributes and ``CALL_FMF``
    records capture ``nnan``/``ninf``/``nsz`` independently.
    """

    available: bool = False
    compiled_math_mode: str = "unknown"  # "fast", "relaxed", "safe", or "unknown"
    fast_math_enabled: bool | None = None
    denorms_disabled: bool | None = None
    fp_contract_allowed: bool = False
    fp_reassociate_allowed: bool = False
    fp_no_nans: bool = False
    fp_no_infs: bool = False
    fp_no_signed_zeros: bool = False
    fp_allow_reciprocal: bool = False
    fp_approx_func: bool = False
    fp_unsafe_algebra: bool = False
    has_implicit_fmuladd: bool = False
    has_explicit_fma: bool = False
    has_fast_transcendental: bool = False
    fmf_mask: int = 0
    binop_fmf_mask: int = 0
    call_fmf_mask: int = 0
    fp_contract_ops: int = 0
    fp_reassoc_ops: int = 0
    fp_flagged_ops: int = 0
    binop_contract_ops: int = 0
    binop_reassoc_ops: int = 0
    binop_flagged_ops: int = 0
    call_contract_ops: int = 0
    call_reassoc_ops: int = 0
    call_flagged_ops: int = 0
    source_pragmas: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    hints: tuple[str, ...] = ()
    has_fast_fmax: bool = False
    has_fast_fmin: bool = False
    has_fp16_transcendental: bool = False
    fast_fmax_intrinsics: tuple[str, ...] = ()
    fast_fmin_intrinsics: tuple[str, ...] = ()
    fp16_transcendentals: tuple[str, ...] = ()
    declared_intrinsics: tuple[str, ...] = ()
    has_fast_tanh: bool = False
    fast_tanh_intrinsics: tuple[str, ...] = ()
    has_fast_exp: bool = False
    fast_exp_intrinsics: tuple[str, ...] = ()
    has_fast_clamp: bool = False
    fast_clamp_intrinsics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "compiled_math_mode": self.compiled_math_mode,
            "fast_math_enabled": self.fast_math_enabled,
            "denorms_disabled": self.denorms_disabled,
            "fp_contract_allowed": self.fp_contract_allowed,
            "fp_reassociate_allowed": self.fp_reassociate_allowed,
            "fp_no_nans": self.fp_no_nans,
            "fp_no_infs": self.fp_no_infs,
            "fp_no_signed_zeros": self.fp_no_signed_zeros,
            "fp_allow_reciprocal": self.fp_allow_reciprocal,
            "fp_approx_func": self.fp_approx_func,
            "fp_unsafe_algebra": self.fp_unsafe_algebra,
            "has_implicit_fmuladd": self.has_implicit_fmuladd,
            "has_explicit_fma": self.has_explicit_fma,
            "has_fast_transcendental": self.has_fast_transcendental,
            "has_fast_fmax": self.has_fast_fmax,
            "has_fast_fmin": self.has_fast_fmin,
            "has_fp16_transcendental": self.has_fp16_transcendental,
            "has_fast_tanh": self.has_fast_tanh,
            "has_fast_exp": self.has_fast_exp,
            "has_fast_clamp": self.has_fast_clamp,
            "fast_fmax_intrinsics": list(self.fast_fmax_intrinsics),
            "fast_fmin_intrinsics": list(self.fast_fmin_intrinsics),
            "fp16_transcendentals": list(self.fp16_transcendentals),
            "fast_tanh_intrinsics": list(self.fast_tanh_intrinsics),
            "fast_exp_intrinsics": list(self.fast_exp_intrinsics),
            "fast_clamp_intrinsics": list(self.fast_clamp_intrinsics),
            "declared_intrinsics": list(self.declared_intrinsics),
            "fmf_mask": self.fmf_mask,
            "binop_fmf_mask": self.binop_fmf_mask,
            "call_fmf_mask": self.call_fmf_mask,
            "fp_contract_ops": self.fp_contract_ops,
            "fp_reassoc_ops": self.fp_reassoc_ops,
            "fp_flagged_ops": self.fp_flagged_ops,
            "binop_contract_ops": self.binop_contract_ops,
            "binop_reassoc_ops": self.binop_reassoc_ops,
            "binop_flagged_ops": self.binop_flagged_ops,
            "call_contract_ops": self.call_contract_ops,
            "call_reassoc_ops": self.call_reassoc_ops,
            "call_flagged_ops": self.call_flagged_ops,
            "source_pragmas": list(self.source_pragmas),
            "flags": list(self.flags),
            "hints": list(self.hints),
        }


def normalize_precision_contract(
    contract: str | Sequence[str] | None,
) -> tuple[str, ...]:
    """Validate and deduplicate opt-in ``precision_contract`` names (fail-closed on unknown values)."""
    if contract is None:
        return ()
    if isinstance(contract, str):
        items: tuple[Any, ...] = (contract,)
    elif isinstance(contract, (bytes, bytearray)):
        raise ValueError(f"precision_contract must be str or sequence of str, got {type(contract).__name__}")
    elif isinstance(contract, (Sequence, set, frozenset)):
        items = tuple(contract)
    else:
        raise ValueError(f"precision_contract must be str or sequence of str, got {type(contract).__name__}")

    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        if not isinstance(raw, str):
            raise ValueError(f"precision_contract items must be strings, got {raw!r}")
        name = raw.strip()
        if name not in VALID_PRECISION_CONTRACTS:
            raise ValueError(
                f"Unknown precision_contract {name!r}; expected one of {sorted(VALID_PRECISION_CONTRACTS)}"
            )
        if name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


def check_precision_contract(
    pa: AirPrecisionMetadata | None,
    contracts: str | Sequence[str] | None,
) -> tuple[list[str], list[str]]:
    """Return ``(violated_contracts, reasons)`` for opt-in contracts (empty lists when satisfied)."""
    norm = normalize_precision_contract(contracts)
    if not norm:
        return [], []
    if pa is None or not pa.available:
        return list(norm), ["air_precision_audit_unavailable"]

    violated: list[str] = []
    reasons: list[str] = []
    for c in norm:
        c_reasons: list[str] = []
        if c == "strict_ieee":
            if pa.compiled_math_mode != "safe":
                c_reasons.append(f"compiled_math_mode={pa.compiled_math_mode!r}!=safe")
            if pa.fp_contract_allowed:
                c_reasons.append("fp_contract_allowed")
            if pa.fp_reassociate_allowed:
                c_reasons.append("fp_reassociate_allowed")
            if pa.fp_no_nans:
                c_reasons.append("fp_no_nans")
            if pa.fp_no_infs:
                c_reasons.append("fp_no_infs")
            if pa.fp_no_signed_zeros:
                c_reasons.append("fp_no_signed_zeros")
            if pa.fp_allow_reciprocal:
                c_reasons.append("fp_allow_reciprocal")
            if pa.fp_approx_func:
                c_reasons.append("fp_approx_func")
            if pa.fp_unsafe_algebra:
                c_reasons.append("fp_unsafe_algebra")
            # Note: Metal unconditionally emits `air.compile.denorms_disable` even under
            # `MTLMathModeSafe` + `#pragma clang fp contract(off) reassociate(off)`, so
            # `denorms_disabled` is reported in `flags` rather than blocking `strict_ieee`.
            if pa.has_fast_transcendental:
                c_reasons.append("has_fast_transcendental")
            if pa.has_fast_fmax:
                c_reasons.append(f"has_fast_fmax({','.join(pa.fast_fmax_intrinsics)})")
            if pa.has_fast_fmin:
                c_reasons.append(f"has_fast_fmin({','.join(pa.fast_fmin_intrinsics)})")
            if pa.has_fp16_transcendental:
                c_reasons.append(f"has_fp16_transcendental({','.join(pa.fp16_transcendentals)})")
            fast_tanh_hits = pa.fast_tanh_intrinsics or tuple(
                s for s in pa.declared_intrinsics if _SYM_FAST_TANH_RE.match(s)
            )
            if pa.has_fast_tanh or fast_tanh_hits:
                c_reasons.append(f"has_fast_tanh({','.join(fast_tanh_hits)})")
            fast_exp_hits = pa.fast_exp_intrinsics or tuple(
                s for s in pa.declared_intrinsics if _SYM_FAST_EXP_RE.match(s)
            )
            if pa.has_fast_exp or fast_exp_hits:
                c_reasons.append(f"has_fast_exp({','.join(fast_exp_hits)})")
            fast_clamp_hits = pa.fast_clamp_intrinsics or tuple(
                s for s in pa.declared_intrinsics if _SYM_FAST_CLAMP_RE.match(s)
            )
            if pa.has_fast_clamp or fast_clamp_hits:
                c_reasons.append(f"has_fast_clamp({','.join(fast_clamp_hits)})")
        elif c == "no_fast_fmax":
            fast_fmax_hits = pa.fast_fmax_intrinsics or tuple(
                s for s in pa.declared_intrinsics if _SYM_FAST_FMAX_RE.match(s)
            )
            if pa.has_fast_fmax or fast_fmax_hits:
                c_reasons.append(f"has_fast_fmax({','.join(fast_fmax_hits)})")
        elif c == "no_fast_fmin":
            fast_fmin_hits = pa.fast_fmin_intrinsics or tuple(
                s for s in pa.declared_intrinsics if _SYM_FAST_FMIN_RE.match(s)
            )
            if pa.has_fast_fmin or fast_fmin_hits:
                c_reasons.append(f"has_fast_fmin({','.join(fast_fmin_hits)})")
        elif c == "no_fast_clamp":
            fast_clamp_hits = pa.fast_clamp_intrinsics or tuple(
                s for s in pa.declared_intrinsics if _SYM_FAST_CLAMP_RE.match(s)
            )
            if pa.has_fast_clamp or fast_clamp_hits:
                c_reasons.append(f"has_fast_clamp({','.join(fast_clamp_hits)})")
        elif c == "no_fast_exp":
            fast_exp_hits = pa.fast_exp_intrinsics or tuple(
                s for s in pa.declared_intrinsics if _SYM_FAST_EXP_RE.match(s)
            )
            if pa.has_fast_exp or fast_exp_hits:
                c_reasons.append(f"has_fast_exp({','.join(fast_exp_hits)})")
        elif c == "no_reassoc":
            if pa.fp_reassociate_allowed:
                c_reasons.append(
                    f"fp_reassociate_allowed(binop={pa.binop_reassoc_ops},call={pa.call_reassoc_ops})"
                )
        elif c == "no_fp16_transcendental":
            if pa.has_fp16_transcendental:
                c_reasons.append(f"has_fp16_transcendental({','.join(pa.fp16_transcendentals)})")
        elif c == "no_fast_tanh":
            fast_tanh_hits = pa.fast_tanh_intrinsics or tuple(
                s for s in pa.declared_intrinsics if _SYM_FAST_TANH_RE.match(s)
            )
            if pa.has_fast_tanh or fast_tanh_hits:
                c_reasons.append(f"has_fast_tanh({','.join(fast_tanh_hits)})")
        if c_reasons:
            violated.append(c)
            reasons.extend(f"{c}:{r}" for r in c_reasons)
    return violated, reasons


@dataclass
class KernelAuditSpec:
    """Specification for a single Metal kernel variant to compile and audit."""

    key: str
    package: str
    module: str
    label: str
    header: str = ""
    source: str = ""
    input_names: tuple[str, ...] = ()
    output_names: tuple[str, ...] = ()
    raw_msl: str | None = None
    func_name: str | None = None
    t_metal: str = "bfloat16_t"
    template_defs: dict[str, str] = field(default_factory=dict)
    buf_overrides: dict[str, str] = field(default_factory=dict)
    atomic_outputs: bool = False
    math_mode: str = "fast"
    min_gpu_generation: str | None = None
    requires_metal4: bool = False
    check_const_device: bool = True
    hot_path: str = ""
    is_hot_path: bool = True
    capture_error: str | None = None
    precision_contract: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.precision_contract = normalize_precision_contract(self.precision_contract)


_TG_SRAM_ELEM_BYTES: dict[str, int] = {
    "half": 2,
    "bfloat": 2,
    "bfloat16_t": 2,
    "float": 4,
    "uint": 4,
    "int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "ushort": 2,
    "short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "uchar": 1,
    "char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "half2": 4,
    "half4": 8,
    "float2": 8,
    "float4": 16,
    "uint2": 8,
    "uint4": 16,
    "bfloat2": 4,
    "bfloat4": 8,
}
_TG_SRAM_DECL_RE = re.compile(
    r"\bthreadgroup\s+("
    + "|".join(sorted(_TG_SRAM_ELEM_BYTES, key=len, reverse=True))
    + r")\s+([A-Za-z_]\w*)\s*\[([^\]]+)\](?:\s*\[([^\]]+)\])?"
)
_COOP_DEST_INIT_AIR_RE = re.compile(r"cooperative_destination_tensor|__tensorops_impl_matmul2d")
_TENSOR_HANDLE_MSL_RE = re.compile(r"\btensor_handle\b|\bMTLTensor\b")
_APPLE9_TENSOR_HANDLE_BLOAT_BYTES = 24_576


def analyze_tg_sram_stride_advisories(msl_source: str | None) -> tuple[str, ...]:
    """Return warn-only static TG-SRAM `64 B / 128 B` bank-conflict & `16 B`-misalignment advisories.

    Grounded in Wave 5/5b dual-chip (`Apple9` M4 Pro & `Apple10` Base M5) `W5-R3` receipts:
      - `64 B / 128 B` strided accesses across lanes incur `1.61x-1.70x` (stride 16) to
        `2.74x-2.87x` (stride 32) TG-SRAM bank-conflict slowdowns.
      - `16 B`-misaligned (`stride % 64 in (16, 48)`) `float4`/`uint4` vector pointer casts
        incur `+31.3%` (Apple10) to `+36.9%` (Apple9) misalignment penalties vs `64 B`-aligned
        accesses.
    """
    if not msl_source or "threadgroup" not in msl_source:
        return ()
    clean = _MSL_LINE_COMMENT_RE.sub("", _MSL_BLOCK_COMMENT_RE.sub("", msl_source))
    lines = clean.splitlines()
    advisories: list[str] = []
    seen: set[str] = set()
    for idx, line in enumerate(lines):
        if "threadgroup" not in line:
            continue
        for m in _TG_SRAM_DECL_RE.finditer(line):
            ty, var, d1, d2 = m.groups()
            elem_b = _TG_SRAM_ELEM_BYTES.get(ty)
            if elem_b is None:
                continue
            stride_el: int | None = None
            if d2 and d2.strip().isdigit():
                stride_el = int(d2.strip())
            elif "*" in d1:
                parts = [p.strip() for p in d1.split("*")]
                if parts[-1].isdigit():
                    stride_el = int(parts[-1])
            if stride_el is None or stride_el <= 0:
                continue
            stride_b = stride_el * elem_b
            window = "\n".join(lines[idx + 1 : min(len(lines), idx + 95)])
            if not window or var not in window:
                continue
            if stride_b >= 64 and (stride_b % 64) == 0:
                has_lane_stride = bool(
                    re.search(
                        rf"\b{re.escape(var)}\s*(?:\[\s*[^\]]*\b(?:lane|tid|lr|row_loc|r|rr)\b\s*\*\s*{stride_el}\b"
                        rf"|\+\s*[^\n;,)]*\b(?:lane|tid|lr|row_loc|r|rr)\b\s*\*\s*{stride_el}\b"
                        rf"|\[\s*[^\]]*\b(?:lane|tid|lr|row_loc)\b[^\]]*\]\s*\[)",
                        window,
                    )
                    or re.search(
                        rf"\bsimdgroup_load\s*\([^;]*\b{re.escape(var)}\b[^;]*,\s*{stride_el}\s*,\s*ulong2\s*\([^)]*\)\s*,\s*true\s*\)",
                        window,
                    )
                )
                if has_lane_stride:
                    tag = f"tg_sram_64b_bank_conflict:{var}"
                    if tag not in seen:
                        seen.add(tag)
                        advisories.append(
                            f"tg_sram_bank_conflict({var}: stride={stride_el} {ty} = {stride_b} B, 64 B multiple): "
                            "strided lane/transposed TG-SRAM access hits 64 B/128 B AGX bank conflicts (1.61x-2.87x); "
                            "consider padding row stride (e.g. +8 half / +4 float) where TG-SRAM permits."
                        )
            elif stride_b >= 16 and (stride_b % 64) in (16, 48) and elem_b <= 4:
                has_vec16_cast = bool(
                    re.search(
                        rf"\(\s*threadgroup\s+(?:float4|uint4|int4)\s*\*\s*\)\s*\(\s*{re.escape(var)}\b",
                        window,
                    )
                )
                if has_vec16_cast:
                    tag = f"tg_sram_16b_misalign:{var}"
                    if tag not in seen:
                        seen.add(tag)
                        advisories.append(
                            f"tg_sram_16b_misalignment({var}: stride={stride_el} {ty} = {stride_b} B): "
                            "16 B-misaligned threadgroup float4/uint4 cast incurs +31-37% Apple9/Apple10 LSU penalty; "
                            "prefer 64 B-aligned row stride or scalar/half4 loads."
                        )
    return tuple(advisories)


def analyze_kernel_hw_advisories(
    msl_source: str | None,
    *,
    spill_bytes: int | None = None,
    text_bytes: int | None = None,
    declared_intrinsics: Sequence[str] = (),
    gpu_generation: str | None = None,
) -> tuple[str, ...]:
    """Return non-blocking Wave 5/5b hardware & compiler root-cause advisories for an audited kernel."""
    advisories: list[str] = []
    clean = (
        _MSL_LINE_COMMENT_RE.sub("", _MSL_BLOCK_COMMENT_RE.sub("", msl_source))
        if msl_source
        else ""
    )

    # 1. Dual/multi cooperative_tensor spill root-cause hint (only when spill_bytes > 0)
    if spill_bytes is not None and int(spill_bytes) > 0:
        coop_src_cnt = clean.count("get_destination_cooperative_tensor")
        coop_air_cnt = sum(1 for sym in declared_intrinsics if _COOP_DEST_INIT_AIR_RE.search(sym))
        if coop_src_cnt >= 2 or coop_air_cnt >= 2:
            advisories.append(
                f"dual_cooperative_tensor_spill({int(spill_bytes)} B): multiple cooperative_tensor destinations "
                "(e.g. cF+cO or cG+cU+cO) force 208-416 B AGX stack spills; stage tile output through "
                "tensor<threadgroup ..., tensor_inline> or direct device store (see metal_mpp_bf16.py)."
            )

    # 2. Apple9 tensor_handle (MTLTensor) backend .text bloat advisory (~43.4 KB vs ~7.7 KB tensor_inline)
    if (
        text_bytes is not None
        and int(text_bytes) >= _APPLE9_TENSOR_HANDLE_BLOAT_BYTES
        and _TENSOR_HANDLE_MSL_RE.search(clean)
    ):
        gen_tag = f" on {gpu_generation}" if gpu_generation else ""
        advisories.append(
            f"tensor_handle_text_bloat({int(text_bytes)} B{gen_tag}): tensor_handle/MTLTensor expands to "
            "~43 KB .text in the Apple9 AGX2 backend vs ~7.7 KB for tensor<..., tensor_inline>; "
            "prefer tensor_inline."
        )

    # 3. Warn-only static TG-SRAM 64 B / 128 B bank-conflict & 16 B misalignment check
    advisories.extend(analyze_tg_sram_stride_advisories(msl_source))
    return tuple(advisories)


@dataclass
class KernelAuditResult:
    """Compilation, Mach-O Field-14 spill, ``const device``, and AIR precision audit result."""

    key: str
    package: str
    module: str
    label: str
    status: str  # "ok", "compile_error", "capture_error", "parse_error", "skipped"
    compile_ok: bool
    spill_bytes: int | None
    tg_sram_bytes: int | None
    max_threads: int | None
    thread_execution_width: int | None
    text_bytes: int | None
    const_device_violation: bool
    const_device_error: str | None = None
    compile_error: str | None = None
    skip_reason: str | None = None
    hot_path: str = ""
    is_hot_path: bool = True
    math_mode: str = "fast"
    compiled_math_mode: str | None = None
    precision_flags: tuple[str, ...] = ()
    precision_audit: AirPrecisionMetadata | None = None
    precision_contract: tuple[str, ...] = ()
    hw_advisories: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.precision_contract = normalize_precision_contract(self.precision_contract)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "key": self.key,
            "package": self.package,
            "module": self.module,
            "label": self.label,
            "status": self.status,
            "compile_ok": self.compile_ok,
            "spill_bytes": self.spill_bytes,
            "tg_sram_bytes": self.tg_sram_bytes,
            "max_threads": self.max_threads,
            "thread_execution_width": self.thread_execution_width,
            "text_bytes": self.text_bytes,
            "const_device_violation": self.const_device_violation,
            "math_mode": self.math_mode,
        }
        if self.compiled_math_mode is not None:
            out["compiled_math_mode"] = self.compiled_math_mode
        if self.precision_flags:
            out["precision_flags"] = list(self.precision_flags)
        if self.precision_contract:
            out["precision_contract"] = list(self.precision_contract)
        if self.precision_audit is not None:
            out["precision_audit"] = self.precision_audit.to_dict()
        if self.hw_advisories:
            out["hw_advisories"] = list(self.hw_advisories)
        if self.const_device_error:
            out["const_device_error"] = self.const_device_error
        if self.compile_error:
            out["compile_error"] = self.compile_error
        if self.skip_reason:
            out["skip_reason"] = self.skip_reason
        if self.hot_path:
            out["hot_path"] = self.hot_path
        if not self.is_hot_path:
            out["is_hot_path"] = False
        return out


@dataclass
class RatchetVerdict:
    """Evaluation result of ``strict`` or ``baseline`` shrink-only ratchet enforcement."""

    passed: bool
    mode: str
    gpu_generation: str
    total_audited: int
    zero_spill_count: int
    spilling_count: int
    skipped_count: int
    compile_error_count: int
    const_device_violation_count: int
    unregistered_modules: list[str]
    failures: list[dict[str, Any]]
    improvements: list[dict[str, Any]]
    legacy_spills: list[dict[str, Any]]
    precision_contract_violation_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "mode": self.mode,
            "gpu_generation": self.gpu_generation,
            "total_audited": self.total_audited,
            "zero_spill_count": self.zero_spill_count,
            "spilling_count": self.spilling_count,
            "skipped_count": self.skipped_count,
            "compile_error_count": self.compile_error_count,
            "const_device_violation_count": self.const_device_violation_count,
            "precision_contract_violation_count": self.precision_contract_violation_count,
            "unregistered_modules": list(self.unregistered_modules),
            "failures": list(self.failures),
            "improvements": list(self.improvements),
            "legacy_spills": list(self.legacy_spills),
        }


# ---------------------------------------------------------------------------
# Pure-Python ctypes Metal.framework Compiler Bridge (Zero GPU Dispatch)
# ---------------------------------------------------------------------------

def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in re.findall(r"\d+", ver or ""):
        parts.append(int(tok))
    return tuple(parts)


class _MetalObjCBridge:
    """Thread-safe pure-Python ``ctypes`` bridge to macOS ``Metal.framework``."""

    def __init__(self) -> None:
        self._objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        self._foundation = ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        self._metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")

        self._objc.objc_getClass.argtypes = [ctypes.c_char_p]
        self._objc.objc_getClass.restype = ctypes.c_void_p
        self._objc.sel_registerName.argtypes = [ctypes.c_char_p]
        self._objc.sel_registerName.restype = ctypes.c_void_p
        self._objc.objc_autoreleasePoolPush.argtypes = []
        self._objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
        self._objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
        self._objc.objc_autoreleasePoolPop.restype = None

        self._metal.MTLCreateSystemDefaultDevice.argtypes = []
        self._metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p

        # Pre-bound objc_msgSend typed callables (ARM64 ABI: direct register passing)
        self._msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void_ptr = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void_bool = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void_i64 = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void_u64 = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)(
            ("objc_msgSend", self._objc)
        )
        self._msg_u64 = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_ptr_cstr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
        )(("objc_msgSend", self._objc))
        self._msg_ptr_ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", self._objc))
        self._msg_bool_i64 = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64
        )(("objc_msgSend", self._objc))
        self._msg_bool_ptr = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", self._objc))
        self._msg_bool_ptr_ptr = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", self._objc))
        self._msg_ptr_ptr_ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", self._objc))
        self._msg_ptr_3ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(("objc_msgSend", self._objc))
        self._msg_pso = ctypes.CFUNCTYPE(
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(("objc_msgSend", self._objc))

        # Cached classes & selectors
        self._cls_nsstring = self._objc.objc_getClass(b"NSString")
        self._cls_nsurl = self._objc.objc_getClass(b"NSURL")
        self._cls_compile_opts = self._objc.objc_getClass(b"MTLCompileOptions")
        self._cls_pso_desc = self._objc.objc_getClass(b"MTLComputePipelineDescriptor")
        self._cls_arch_desc = self._objc.objc_getClass(b"MTLBinaryArchiveDescriptor")
        if not all((
            self._cls_nsstring,
            self._cls_nsurl,
            self._cls_compile_opts,
            self._cls_pso_desc,
            self._cls_arch_desc,
        )):
            raise RuntimeError("Required Objective-C Metal/Foundation classes could not be resolved")

        self._sel_new = self._objc.sel_registerName(b"new")
        self._sel_release = self._objc.sel_registerName(b"release")
        self._sel_name = self._objc.sel_registerName(b"name")
        self._sel_utf8 = self._objc.sel_registerName(b"UTF8String")
        self._sel_str_utf8 = self._objc.sel_registerName(b"stringWithUTF8String:")
        self._sel_file_url = self._objc.sel_registerName(b"fileURLWithPath:")
        self._sel_loc_desc = self._objc.sel_registerName(b"localizedDescription")
        self._sel_responds = self._objc.sel_registerName(b"respondsToSelector:")
        self._sel_supports_family = self._objc.sel_registerName(b"supportsFamily:")
        self._sel_set_math_mode = self._objc.sel_registerName(b"setMathMode:")
        self._sel_set_fast_math = self._objc.sel_registerName(b"setFastMathEnabled:")
        self._sel_set_lang_ver = self._objc.sel_registerName(b"setLanguageVersion:")
        self._sel_new_lib = self._objc.sel_registerName(b"newLibraryWithSource:options:error:")
        self._sel_new_fn = self._objc.sel_registerName(b"newFunctionWithName:")
        self._sel_set_comp_fn = self._objc.sel_registerName(b"setComputeFunction:")
        self._sel_new_pso = self._objc.sel_registerName(
            b"newComputePipelineStateWithDescriptor:options:reflection:error:"
        )
        self._sel_max_threads = self._objc.sel_registerName(b"maxTotalThreadsPerThreadgroup")
        self._sel_exec_width = self._objc.sel_registerName(b"threadExecutionWidth")
        self._sel_tg_mem = self._objc.sel_registerName(b"staticThreadgroupMemoryLength")
        self._sel_new_arch = self._objc.sel_registerName(b"newBinaryArchiveWithDescriptor:error:")
        self._sel_add_fn = self._objc.sel_registerName(
            b"addComputePipelineFunctionsWithDescriptor:error:"
        )
        self._sel_serialize = self._objc.sel_registerName(b"serializeToURL:error:")

        pool = self._objc.objc_autoreleasePoolPush()
        try:
            self._dev = self._metal.MTLCreateSystemDefaultDevice()
        finally:
            self._objc.objc_autoreleasePoolPop(pool)
        if not self._dev:
            raise RuntimeError("MTLCreateSystemDefaultDevice() returned NULL")
        self._cached_host_info: HostMetalInfo | None = None

    def _nsstr(self, s: str) -> int:
        return int(self._msg_ptr_cstr(self._cls_nsstring, self._sel_str_utf8, s.encode("utf-8")) or 0)

    def _py_str(self, ns: int | None) -> str:
        if not ns:
            return ""
        raw = self._msg_cstr(ns, self._sel_utf8)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _err_str(self, err_ptr: ctypes.c_void_p) -> str:
        if not err_ptr.value:
            return ""
        desc = self._msg_ptr(err_ptr.value, self._sel_loc_desc)
        return self._py_str(desc)

    def _make_compile_options(self, math_mode: str = "fast", language_version: int | None = None) -> int:
        opts = int(self._msg_ptr(self._cls_compile_opts, self._sel_new) or 0)
        if not opts:
            raise RuntimeError("MTLCompileOptions new returned NULL")
        try:
            mm_val = _MTL_MATH_MODE.get(math_mode, _MTL_MATH_MODE["fast"])
            if self._msg_bool_ptr(opts, self._sel_responds, self._sel_set_math_mode):
                self._msg_void_i64(opts, self._sel_set_math_mode, mm_val)
            elif self._msg_bool_ptr(opts, self._sel_responds, self._sel_set_fast_math):
                self._msg_void_bool(opts, self._sel_set_fast_math, mm_val != 0)
            if language_version is not None:
                self._msg_void_u64(opts, self._sel_set_lang_ver, int(language_version))
        except Exception:
            self._msg_void(opts, self._sel_release)
            raise
        return opts

    def host_info(self) -> HostMetalInfo:
        if self._cached_host_info is not None:
            return self._cached_host_info
        pool = self._objc.objc_autoreleasePoolPush()
        try:
            name_ns = self._msg_ptr(self._dev, self._sel_name)
            dev_name = self._py_str(name_ns)
            supports_a7 = False
            supports_a8 = False
            supports_a9 = False
            supports_a10 = False
            supports_m4 = False
            if self._msg_bool_ptr(self._dev, self._sel_responds, self._sel_supports_family):
                supports_a7 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_APPLE7))
                supports_a8 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_APPLE8))
                supports_a9 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_APPLE9))
                supports_a10 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_APPLE10))
                supports_m4 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_METAL4))

            dl = dev_name.lower()
            mac_ver = platform.mac_ver()[0]
            ver_t = _parse_version_tuple(mac_ver)
            # Base M5 can report supportsFamily(Apple10)==False on some macOS builds while
            # advertising "Apple M5" as device name; check both.
            if "m6" in dl:
                gen = "apple11"
            elif supports_a10 or "m5" in dl:
                gen = "apple10"
            elif supports_a9 or "m4" in dl:
                gen = "apple9"
            elif supports_a8 or "m3" in dl:
                gen = "apple8"
            elif supports_a7 or "m2" in dl or "m1" in dl:
                gen = "apple7"
            else:
                gen = "unknown"

            has_nax = (gen in ("apple10", "apple11")) and (not ver_t or ver_t >= (26, 2))
            info = HostMetalInfo(
                available=True,
                device_name=dev_name,
                gpu_generation=gen,
                macos_version=mac_ver,
                supports_metal4=supports_m4,
                supports_apple10_nax=has_nax,
            )
            self._cached_host_info = info
            return info
        finally:
            self._objc.objc_autoreleasePoolPop(pool)

    def check_frontend(
        self,
        msl_source: str,
        *,
        math_mode: str = "fast",
        language_version: int | None = None,
    ) -> tuple[bool, str]:
        """Front-end MSL compilation only (no PSO/archive). Used for constant-buffer guard."""
        pool = self._objc.objc_autoreleasePoolPush()
        opts = 0
        lib = 0
        try:
            opts = self._make_compile_options(math_mode=math_mode, language_version=language_version)
            src_ns = self._nsstr(msl_source)
            if not src_ns:
                return False, "NSString conversion failed for MSL source"
            err = ctypes.c_void_p(0)
            lib = int(
                self._msg_ptr_3ptr(
                    self._dev,
                    self._sel_new_lib,
                    src_ns,
                    opts,
                    ctypes.byref(err),
                )
                or 0
            )
            if not lib:
                return False, self._err_str(err)
            return True, ""
        finally:
            if lib:
                self._msg_void(lib, self._sel_release)
            if opts:
                self._msg_void(opts, self._sel_release)
            self._objc.objc_autoreleasePoolPop(pool)

    def compile_to_archive(
        self,
        msl_source: str,
        func_name: str,
        *,
        math_mode: str = "fast",
        language_version: int | None = None,
    ) -> dict[str, Any]:
        """Compile MSL -> PSO + serialized MTLBinaryArchive bytes on CPU."""
        pool = self._objc.objc_autoreleasePoolPush()
        owned: list[int] = []
        try:
            opts = self._make_compile_options(math_mode=math_mode, language_version=language_version)
            owned.append(opts)

            src_ns = self._nsstr(msl_source)
            if not src_ns:
                return {"ok": False, "error": "NSString conversion failed for MSL source"}

            err = ctypes.c_void_p(0)
            lib = int(
                self._msg_ptr_3ptr(
                    self._dev,
                    self._sel_new_lib,
                    src_ns,
                    opts,
                    ctypes.byref(err),
                )
                or 0
            )
            if not lib:
                return {"ok": False, "error": f"compile error: {self._err_str(err)}"}
            owned.append(lib)

            fn_ns = self._nsstr(func_name)
            if not fn_ns:
                return {"ok": False, "error": f"NSString conversion failed for function name: {func_name}"}
            fn = int(self._msg_ptr_ptr(lib, self._sel_new_fn, fn_ns) or 0)
            if not fn:
                return {"ok": False, "error": f"function not found: {func_name}"}
            owned.append(fn)

            desc = int(self._msg_ptr(self._cls_pso_desc, self._sel_new) or 0)
            if not desc:
                return {"ok": False, "error": "MTLComputePipelineDescriptor new returned NULL"}
            owned.append(desc)
            self._msg_void_ptr(desc, self._sel_set_comp_fn, fn)

            err_pso = ctypes.c_void_p(0)
            pso = int(
                self._msg_pso(
                    self._dev,
                    self._sel_new_pso,
                    desc,
                    0,  # MTLPipelineOptionNone
                    None,
                    ctypes.byref(err_pso),
                )
                or 0
            )
            if not pso:
                return {"ok": False, "error": f"PSO error: {self._err_str(err_pso)}"}
            owned.append(pso)

            max_threads = int(self._msg_u64(pso, self._sel_max_threads))
            exec_width = int(self._msg_u64(pso, self._sel_exec_width))
            tg_mem = int(self._msg_u64(pso, self._sel_tg_mem))

            adesc = int(self._msg_ptr(self._cls_arch_desc, self._sel_new) or 0)
            if not adesc:
                return {"ok": False, "error": "MTLBinaryArchiveDescriptor new returned NULL"}
            owned.append(adesc)

            err_arch = ctypes.c_void_p(0)
            arch = int(
                self._msg_ptr_ptr_ptr(
                    self._dev,
                    self._sel_new_arch,
                    adesc,
                    ctypes.byref(err_arch),
                )
                or 0
            )
            if not arch:
                return {"ok": False, "error": f"binary archive init error: {self._err_str(err_arch)}"}
            owned.append(arch)

            err_arch.value = 0
            added = bool(
                self._msg_bool_ptr_ptr(arch, self._sel_add_fn, desc, ctypes.byref(err_arch))
            )
            if not added:
                return {"ok": False, "error": f"binary archive add error: {self._err_str(err_arch)}"}

            with tempfile.TemporaryDirectory(prefix="fs_spill_guard_") as td:
                out_path = os.path.join(td, "archive.bin")
                out_ns = self._nsstr(out_path)
                url = int(self._msg_ptr_ptr(self._cls_nsurl, self._sel_file_url, out_ns) or 0) if out_ns else 0
                if not url:
                    return {"ok": False, "error": "NSURL fileURLWithPath returned NULL"}
                err_arch.value = 0
                saved = bool(
                    self._msg_bool_ptr_ptr(arch, self._sel_serialize, url, ctypes.byref(err_arch))
                )
                if not saved:
                    return {
                        "ok": False,
                        "error": f"binary archive serialize error: {self._err_str(err_arch)}",
                    }
                arch_bytes = Path(out_path).read_bytes()

            return {
                "ok": True,
                "max_threads": max_threads,
                "thread_execution_width": exec_width,
                "tg_sram_bytes": tg_mem,
                "archive_bytes": arch_bytes,
            }
        finally:
            for obj in reversed(owned):
                if obj:
                    self._msg_void(obj, self._sel_release)
            self._objc.objc_autoreleasePoolPop(pool)


_BRIDGE_LOCK = threading.Lock()
_BRIDGE_SINGLETON: _MetalObjCBridge | None = None
_BRIDGE_INIT_ERROR: str | None = None


def _get_bridge() -> _MetalObjCBridge:
    global _BRIDGE_SINGLETON, _BRIDGE_INIT_ERROR
    if _BRIDGE_SINGLETON is not None:
        return _BRIDGE_SINGLETON
    with _BRIDGE_LOCK:
        if _BRIDGE_SINGLETON is not None:
            return _BRIDGE_SINGLETON
        if _BRIDGE_INIT_ERROR is not None:
            raise RuntimeError(_BRIDGE_INIT_ERROR)
        if platform.system() != "Darwin":
            _BRIDGE_INIT_ERROR = "Metal.framework compiler requires macOS (Darwin)."
            raise RuntimeError(_BRIDGE_INIT_ERROR)
        try:
            _BRIDGE_SINGLETON = _MetalObjCBridge()
            return _BRIDGE_SINGLETON
        except Exception as exc:
            _BRIDGE_INIT_ERROR = f"Failed to initialize Metal.framework bridge: {exc}"
            raise RuntimeError(_BRIDGE_INIT_ERROR) from exc


def is_metal_compiler_available() -> bool:
    """Return True if the host macOS Metal.framework CPU compiler is available."""
    try:
        _get_bridge()
        return True
    except Exception:
        return False


def detect_host_metal_info() -> HostMetalInfo:
    """Query host GPU family, device name, macOS version, and Metal 4/NAX capabilities."""
    if platform.system() != "Darwin":
        return HostMetalInfo(
            available=False,
            device_name="unavailable",
            gpu_generation="unknown",
            macos_version=platform.platform(),
            supports_metal4=False,
            supports_apple10_nax=False,
        )
    try:
        return _get_bridge().host_info()
    except Exception:
        return HostMetalInfo(
            available=False,
            device_name="unavailable",
            gpu_generation="unknown",
            macos_version=platform.mac_ver()[0],
            supports_metal4=False,
            supports_apple10_nax=False,
        )


# ---------------------------------------------------------------------------
# Apple9 / Apple10 AGX Mach-O __GPU_METADATA,__compute Field-14 Parser
# ---------------------------------------------------------------------------

def parse_agx_binary_metadata(arch_bytes: bytes) -> AgxBinaryMetadata:
    """Parse Apple AGX Mach-O ``__GPU_METADATA,__compute`` FlatBuffer Field-14 spill bytes.

    Scans embedded 64-bit Mach-O images (``MH_MAGIC_64 = 0xFEEDFACF``) inside a serialized
    ``MTLBinaryArchive``. When multiple Mach-O slices exist, reports the maximum observed
    stack spill byte count (fail-closed worst case). Returns ``stack_spill_bytes=None`` if
    no valid ``__GPU_METADATA,__compute`` FlatBuffer table is present OR if ANY slice's
    ``__GPU_METADATA,__compute`` section is truncated or fails FlatBuffer bounds validation.
    """
    magic_le = b"\xcf\xfa\xed\xfe"  # MH_MAGIC_64
    n_bytes = len(arch_bytes)
    stack_spill_bytes: int | None = None
    text_bytes: int | None = None
    macho_count = 0
    inner_fields_out: dict[int, int] = {}
    corrupt = False

    def _read_fb_table(
        fb: bytes,
        tbl_pos: int,
        required_u32_fields: tuple[int, ...] = (),
    ) -> tuple[dict[int, tuple[int, int]] | None, int]:
        fb_len = len(fb)
        if tbl_pos < 0 or tbl_pos + 4 > fb_len:
            return None, 0
        vt_rel = struct.unpack_from("<i", fb, tbl_pos)[0]
        vt_pos = tbl_pos - vt_rel
        if vt_pos < 0 or vt_pos + 4 > fb_len:
            return None, 0
        vt_sz, obj_sz = struct.unpack_from("<HH", fb, vt_pos)
        if vt_sz < 4 or (vt_sz % 2) != 0 or vt_pos + vt_sz > fb_len:
            return None, 0
        if obj_sz < 4 or tbl_pos + obj_sz > fb_len:
            return None, 0
        n_f = (vt_sz - 4) // 2
        out_f: dict[int, tuple[int, int]] = {}
        for fi in range(n_f):
            foff = struct.unpack_from("<H", fb, vt_pos + 4 + 2 * fi)[0]
            if foff == 0:
                continue
            if foff < 4 or foff >= obj_sz or tbl_pos + foff >= fb_len:
                return None, 0
            if fi in required_u32_fields and (foff + 4 > obj_sz or tbl_pos + foff + 4 > fb_len):
                return None, 0
            if foff + 4 <= obj_sz and tbl_pos + foff + 4 <= fb_len:
                fpos = tbl_pos + foff
                out_f[fi] = (fpos, int(struct.unpack_from("<I", fb, fpos)[0]))
        return out_f, n_f

    for match in re.finditer(re.escape(magic_le), arch_bytes):
        off = match.start()
        if off + 32 > n_bytes:
            continue
        _magic, _cputype, _cpusubtype, _filetype, ncmds, sizeofcmds, _flags, _ = struct.unpack_from(
            "<IIIIIIII", arch_bytes, off
        )
        cmds_end = off + 32 + sizeofcmds
        if ncmds == 0 or ncmds > 128 or cmds_end > n_bytes:
            continue

        pos = off + 32
        sections: list[tuple[str, str, int, int]] = []
        valid = True
        for _ in range(ncmds):
            if pos + 8 > cmds_end:
                valid = False
                break
            cmd, cmdsize = struct.unpack_from("<II", arch_bytes, pos)
            if cmdsize < 8 or pos + cmdsize > cmds_end:
                valid = False
                break
            if cmd == 0x19:  # LC_SEGMENT_64
                if cmdsize < 72:
                    valid = False
                    break
                nsects = struct.unpack_from("<I", arch_bytes, pos + 64)[0]
                if 72 + nsects * 80 > cmdsize:
                    valid = False
                    break
                spos = pos + 72
                for _ in range(nsects):
                    sectname = arch_bytes[spos : spos + 16].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    segname = arch_bytes[spos + 16 : spos + 32].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    _addr, s_size, s_off = struct.unpack_from("<QQI", arch_bytes, spos + 32)
                    sections.append((segname, sectname, int(s_size), int(s_off)))
                    spos += 80
            pos += cmdsize

        if not valid or not sections:
            continue
        macho_count += 1

        for segname, sectname, s_size, s_off in sections:
            if sectname == "__text":
                text_bytes = max(text_bytes or 0, s_size)
            elif segname == "__GPU_METADATA" and sectname == "__compute":
                fb_start = off + s_off
                fb_end = fb_start + s_size
                if s_size < 16 or s_off < 32 or fb_end > n_bytes:
                    corrupt = True
                    break
                fb = arch_bytes[fb_start:fb_end]
                root = struct.unpack_from("<I", fb, 0)[0]
                root_fields, _ = _read_fb_table(fb, root, required_u32_fields=(0,))
                if root_fields is None or 0 not in root_fields:
                    corrupt = True
                    break
                f0_pos, f0_val = root_fields[0]
                inner_fields, inner_n_f = _read_fb_table(fb, f0_pos + f0_val, required_u32_fields=(14,))
                if inner_fields is None or inner_n_f == 0:
                    corrupt = True
                    break
                # FlatBuffers omits default-zero scalar fields; validated vtable + object bounds guarantee 0 B
                spill = int(inner_fields[14][1]) if 14 in inner_fields else 0
                if stack_spill_bytes is None or spill > stack_spill_bytes:
                    stack_spill_bytes = spill
                    inner_fields_out = {k: v[1] for k, v in inner_fields.items()}
        if corrupt:
            break

    if corrupt:
        return AgxBinaryMetadata(
            stack_spill_bytes=None,
            text_bytes=text_bytes,
            macho_count=macho_count,
            archive_bytes=n_bytes,
            inner_fields={},
        )

    return AgxBinaryMetadata(
        stack_spill_bytes=stack_spill_bytes,
        text_bytes=text_bytes,
        macho_count=macho_count,
        archive_bytes=n_bytes,
        inner_fields=inner_fields_out,
    )


# ---------------------------------------------------------------------------
# Compiled AIR LLVM Bitcode Precision / mathMode / Contraction Audit (atoms-style)
# ---------------------------------------------------------------------------

class _LlvmBitReader:
    """Bounds-checked LSB-first bitstream reader for LLVM bitcode (``BC\\xc0\\xde``)."""

    __slots__ = ("data", "bitpos", "nbits")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.bitpos = 0
        self.nbits = len(data) * 8

    def read(self, n: int) -> int:
        if n <= 0:
            return 0
        bp = self.bitpos
        if bp + n > self.nbits:
            raise ValueError("Unexpected EOF in LLVM bitcode stream")
        val = 0
        shift = 0
        data = self.data
        while n > 0:
            bi = bp >> 3
            bo = bp & 7
            take = min(n, 8 - bo)
            val |= ((data[bi] >> bo) & ((1 << take) - 1)) << shift
            bp += take
            shift += take
            n -= take
        self.bitpos = bp
        return val

    def read_vbr(self, width: int) -> int:
        if width < 2 or width > 32:
            raise ValueError(f"Invalid VBR width {width}")
        piece_mask = (1 << (width - 1)) - 1
        cont_bit = 1 << (width - 1)
        max_chunks = (64 // (width - 1)) + 2
        val = 0
        shift = 0
        for _ in range(max_chunks):
            piece = self.read(width)
            val |= (piece & piece_mask) << shift
            if not (piece & cont_bit):
                return val
            shift += width - 1
        raise ValueError("Unbounded VBR integer in LLVM bitcode stream")

    def align32(self) -> None:
        rem = self.bitpos & 31
        if rem:
            self.bitpos += 32 - rem
            if self.bitpos > self.nbits:
                raise ValueError("32-bit alignment past EOF in LLVM bitcode stream")

    def read_char6(self) -> int:
        v = self.read(6)
        if v < 26:
            return ord("a") + v
        if v < 52:
            return ord("A") + (v - 26)
        if v < 62:
            return ord("0") + (v - 52)
        return ord(".") if v == 62 else ord("_")


def _extract_msl_fp_pragmas(msl_source: str | None) -> tuple[str, ...]:
    """Return sorted unique ``#pragma clang fp ...`` and ``#pragma STDC FP_CONTRACT ...`` directives."""
    if not msl_source:
        return ()
    no_blk = _MSL_BLOCK_COMMENT_RE.sub(
        lambda m: "".join("\n" if ch == "\n" else " " for ch in m.group(0)),
        msl_source,
    )
    clean = _MSL_LINE_COMMENT_RE.sub("", no_blk)
    found: set[str] = set()
    for lm in _MSL_CLANG_FP_PRAGMA_LINE_RE.finditer(clean):
        for cm in _MSL_CLANG_FP_CLAUSE_RE.finditer(lm.group(1)):
            found.add(f"{cm.group(1)}({cm.group(2)})")
    for sm in _MSL_STDC_FP_CONTRACT_RE.finditer(clean):
        found.add(f"stdc_fp_contract({sm.group(1).lower()})")
    return tuple(sorted(found))


def _unwrap_bitcode_section(sec: bytes) -> bytes | None:
    """Return raw ``BC\\xc0\\xde`` payload from either a bitcode wrapper (``0x0B17C0DE``) or raw bitcode."""
    if len(sec) >= 20 and sec[:4] == b"\xde\xc0\x17\x0b":
        _wrap, _ver, w_off, w_sz, _cpu = struct.unpack_from("<IIIII", sec, 0)
        if w_off >= 20 and w_sz >= 8 and w_off + w_sz <= len(sec):
            bc = sec[w_off : w_off + w_sz]
            if bc[:4] == b"BC\xc0\xde":
                return bc
        return None
    if len(sec) >= 8 and sec[:4] == b"BC\xc0\xde":
        return sec
    return None


def _extract_bitcodes_from_metallib(mlib: bytes) -> list[bytes]:
    """Extract embedded LLVM AIR bitcode slice(s) from a Metal library (``MTLB``) image."""
    if len(mlib) < 88 or mlib[:4] != b"MTLB":
        return []
    bc_sec_off, bc_sec_sz = struct.unpack_from("<QQ", mlib, 72)
    if bc_sec_off < 88 or bc_sec_sz < 8 or bc_sec_off + bc_sec_sz > len(mlib):
        return []
    sec = mlib[bc_sec_off : bc_sec_off + bc_sec_sz]
    out: list[bytes] = []
    if len(sec) >= 20 and sec[:4] == b"\xde\xc0\x17\x0b":
        pos = 0
        sec_len = len(sec)
        while pos + 20 <= sec_len and sec[pos : pos + 4] == b"\xde\xc0\x17\x0b":
            _wrap, _ver, w_off, w_sz, _cpu = struct.unpack_from("<IIIII", sec, pos)
            if w_off < 20 or w_sz < 8 or pos + w_off + w_sz > sec_len:
                break
            bc = sec[pos + w_off : pos + w_off + w_sz]
            if bc[:4] != b"BC\xc0\xde":
                break
            out.append(bc)
            nxt = pos + w_off + w_sz
            if nxt <= pos:
                break
            pos = (nxt + 3) & ~3
        return out
    bc = _unwrap_bitcode_section(sec)
    return [bc] if bc is not None else []


def _extract_metallib_bitcodes(arch_bytes: bytes) -> list[bytes]:
    """Extract LLVM AIR bitcode payload(s) from a serialized ``MTLBinaryArchive``, ``MTLB``, or raw bitcode."""
    if not arch_bytes:
        return []
    direct = _unwrap_bitcode_section(arch_bytes)
    if direct is not None:
        return [direct]
    if arch_bytes[:4] == b"MTLB":
        return _extract_bitcodes_from_metallib(arch_bytes)

    out: list[bytes] = []
    magic_le = b"\xcf\xfa\xed\xfe"  # MH_MAGIC_64
    n_bytes = len(arch_bytes)
    for match in re.finditer(re.escape(magic_le), arch_bytes):
        off = match.start()
        if off + 32 > n_bytes:
            continue
        _magic, _cputype, _cpusubtype, _filetype, ncmds, sizeofcmds, _flags, _ = struct.unpack_from(
            "<IIIIIIII", arch_bytes, off
        )
        cmds_end = off + 32 + sizeofcmds
        if ncmds == 0 or ncmds > 128 or cmds_end > n_bytes:
            continue
        pos = off + 32
        valid = True
        sections: list[tuple[str, str, int, int]] = []
        for _ in range(ncmds):
            if pos + 8 > cmds_end:
                valid = False
                break
            cmd, cmdsize = struct.unpack_from("<II", arch_bytes, pos)
            if cmdsize < 8 or pos + cmdsize > cmds_end:
                valid = False
                break
            if cmd == 0x19:  # LC_SEGMENT_64
                if cmdsize < 72:
                    valid = False
                    break
                nsects = struct.unpack_from("<I", arch_bytes, pos + 64)[0]
                if 72 + nsects * 80 > cmdsize:
                    valid = False
                    break
                spos = pos + 72
                for _ in range(nsects):
                    sectname = arch_bytes[spos : spos + 16].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    segname = arch_bytes[spos + 16 : spos + 32].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    _addr, s_size, s_off = struct.unpack_from("<QQI", arch_bytes, spos + 32)
                    sections.append((segname, sectname, int(s_size), int(s_off)))
                    spos += 80
            pos += cmdsize
        if not valid:
            continue
        for segname, sectname, s_size, s_off in sections:
            if segname == "__TEXT" and sectname == "__metallib":
                m_start = off + s_off
                m_end = m_start + s_size
                if s_off >= 32 and s_size >= 88 and m_end <= n_bytes:
                    out.extend(_extract_bitcodes_from_metallib(arch_bytes[m_start:m_end]))
    return out


def _is_valid_ascii_symbol(raw: bytes) -> bool:
    return bool(raw) and len(raw) <= 4096 and all(0x21 <= b <= 0x7E for b in raw)


def _scan_air_bitcode(bc: bytes) -> dict[str, Any]:
    """Decode AIR compile metadata, function FP attributes, FastMathFlags, and exact symbol-bounded intrinsics."""
    if len(bc) < 8 or bc[:4] != b"BC\xc0\xde":
        raise ValueError("Invalid LLVM bitcode magic")

    reader = _LlvmBitReader(bc[4:])
    global_abbrevs: dict[int, list[list[tuple[str | int, int | None]]]] = {}
    air_compile_flags: set[str] = set()
    fn_fp_attrs: dict[str, str] = {}
    strtab_chunks: list[bytes] = []
    fn_strtab_spans: list[tuple[int, int]] = []

    fmf_union = 0
    binop_fmf_union = 0
    call_fmf_union = 0
    binop_flagged_ops = 0
    binop_contract_ops = 0
    binop_reassoc_ops = 0
    call_flagged_ops = 0
    call_contract_ops = 0
    call_reassoc_ops = 0

    def _read_abbrev_def() -> list[tuple[str | int, int | None]]:
        num_ops = reader.read_vbr(5)
        if num_ops > (reader.nbits - reader.bitpos):
            raise ValueError("Abbreviation operand count exceeds remaining bitcode bits")
        ops: list[tuple[str | int, int | None]] = []
        for _ in range(num_ops):
            if reader.read(1):
                ops.append(("lit", reader.read_vbr(8)))
            else:
                enc = reader.read(3)
                if enc in (1, 2):
                    ops.append((enc, reader.read_vbr(5)))
                elif enc == 3:
                    ops.append(("array", None))
                elif enc == 4:
                    ops.append(("char6", None))
                elif enc == 5:
                    ops.append(("blob", None))
                else:
                    raise ValueError(f"Unsupported LLVM abbrev encoding {enc}")
        return ops

    def _read_op(op: tuple[str | int, int | None]) -> int:
        kind, arg = op
        if kind == "lit":
            return int(arg or 0)
        if kind == 1:
            return reader.read(int(arg or 0))
        if kind == 2:
            return reader.read_vbr(int(arg or 2))
        if kind == "char6":
            return reader.read_char6()
        raise ValueError(f"Unexpected abbrev operand {op!r}")

    def _read_abbrev_record(ops: list[tuple[str | int, int | None]]) -> tuple[int, list[Any]]:
        vals: list[Any] = []
        i = 0
        n = len(ops)
        while i < n:
            kind, _ = ops[i]
            if kind == "array":
                if i + 1 >= n:
                    raise ValueError("Truncated array abbreviation")
                elt_op = ops[i + 1]
                elt_kind, elt_arg = elt_op
                if elt_kind in ("lit", "array", "blob") or (elt_kind == 1 and int(elt_arg or 0) <= 0):
                    raise ValueError(f"Invalid zero-bit or non-scalar array element abbreviation {elt_op!r}")
                count = reader.read_vbr(6)
                if count > (reader.nbits - reader.bitpos):
                    raise ValueError("Array element count exceeds remaining bitcode bits")
                for _ in range(count):
                    vals.append(_read_op(elt_op))
                i += 2
            elif kind == "blob":
                count = reader.read_vbr(6)
                reader.align32()
                byte_off = reader.bitpos >> 3
                if byte_off + count > len(reader.data):
                    raise ValueError("Blob extends past EOF in LLVM bitcode")
                vals.append(reader.data[byte_off : byte_off + count])
                reader.bitpos += count * 8
                reader.align32()
                i += 1
            else:
                vals.append(_read_op(ops[i]))
                i += 1
        if not vals:
            raise ValueError("Empty abbreviated LLVM bitcode record")
        return int(vals[0]), vals[1:]

    def _handle_record(bid: int, code: int, ops: list[Any]) -> None:
        nonlocal fmf_union, binop_fmf_union, call_fmf_union
        nonlocal binop_flagged_ops, binop_contract_ops, binop_reassoc_ops
        nonlocal call_flagged_ops, call_contract_ops, call_reassoc_ops
        if bid == 8 and code == 8 and len(ops) >= 2:  # MODULE_CODE_FUNCTION
            off = int(ops[0])
            sz = int(ops[1])
            fn_strtab_spans.append((off, sz))
        elif bid == 15:  # METADATA_BLOCK_ID
            if code == 35 and len(ops) >= 3 and isinstance(ops[2], bytes):
                # METADATA_STRINGS: [num_strings, str_offset, blob] with bit-packed VBR6 lengths
                num_strs = int(ops[0])
                str_off = int(ops[1])
                blob = ops[2]
                if 0 <= str_off <= len(blob):
                    len_reader = _LlvmBitReader(blob[:str_off])
                    pos = str_off
                    for _ in range(num_strs):
                        slen = len_reader.read_vbr(6)
                        if pos + slen > len(blob):
                            break
                        raw_s = blob[pos : pos + slen]
                        pos += slen
                        if raw_s.startswith(b"air.compile."):
                            air_compile_flags.add(raw_s.decode("ascii", errors="replace"))
            elif code == 1 and ops and all(isinstance(x, int) and 0 <= x < 256 for x in ops):
                raw_s = bytes(ops)
                if raw_s.startswith(b"air.compile."):
                    air_compile_flags.add(raw_s.decode("ascii", errors="replace"))
        elif bid == 10 and code == 3 and len(ops) >= 2:  # PARAMATTR_GROUP_BLOCK_ID / ENTRY
            # Function-level attribute group has param index == 0xFFFFFFFF (~0U)
            if int(ops[1]) == 0xFFFFFFFF:
                i = 2
                n = len(ops)
                while i < n:
                    kind = int(ops[i])
                    i += 1
                    if kind == 0:  # enum attribute
                        i += 1
                    elif kind == 1:  # integer attribute
                        i += 2
                    elif kind == 3:  # string attribute
                        while i < n and int(ops[i]) != 0:
                            i += 1
                        i += 1
                    elif kind == 4:  # string key=value attribute
                        kb = bytearray()
                        while i < n and int(ops[i]) != 0:
                            kb.append(int(ops[i]) & 0xFF)
                            i += 1
                        i += 1
                        vb = bytearray()
                        while i < n and int(ops[i]) != 0:
                            vb.append(int(ops[i]) & 0xFF)
                            i += 1
                        i += 1
                        ks = kb.decode("ascii", errors="replace")
                        if "fp-math" in ks or "denormal" in ks:
                            vs = vb.decode("ascii", errors="replace")
                            if fn_fp_attrs.get(ks) != "true":
                                fn_fp_attrs[ks] = vs
                    elif kind == 5:  # type attribute (default type)
                        i += 1
                    elif kind == 6:  # type attribute with explicit type ID
                        i += 2
                    else:
                        break
        elif bid == 23 and code == 1 and ops and isinstance(ops[0], bytes):  # STRTAB_BLOCK_ID
            strtab_chunks.append(ops[0])
        elif bid == 12:  # FUNCTION_BLOCK_ID
            if code == 2:  # FUNC_CODE_INST_BINOP
                fl = 0
                if len(ops) == 4 and int(ops[2]) in _LLVM_FP_BINOP_OPCODES:
                    cand = int(ops[3])
                    if 0 <= cand <= 0xFF and (cand & _LLVM_FMF_FP_EXCLUSIVE_MASK):
                        fl = cand & 0xFF
                elif len(ops) == 5 and int(ops[3]) in _LLVM_FP_BINOP_OPCODES:
                    cand = int(ops[4])
                    if 0 <= cand <= 0xFF and (cand & _LLVM_FMF_FP_EXCLUSIVE_MASK):
                        fl = cand & 0xFF
                if fl:
                    fmf_union |= fl
                    binop_fmf_union |= fl
                    binop_flagged_ops += 1
                    if fl & _LLVM_FMF_ALLOW_CONTRACT:
                        binop_contract_ops += 1
                    if fl & _LLVM_FMF_ALLOW_REASSOC:
                        binop_reassoc_ops += 1
            elif code == 34 and len(ops) >= 3:  # FUNC_CODE_INST_CALL
                ccinfo = int(ops[1])
                if ccinfo & _LLVM_CALL_FMF_BIT:
                    raw_fl = int(ops[2])
                    if 0 <= raw_fl <= 0xFF and (raw_fl & 0xFF):
                        fl = raw_fl & 0xFF
                        fmf_union |= fl
                        call_fmf_union |= fl
                        call_flagged_ops += 1
                        if fl & _LLVM_FMF_ALLOW_CONTRACT:
                            call_contract_ops += 1
                        if fl & _LLVM_FMF_ALLOW_REASSOC:
                            call_reassoc_ops += 1

    # Only descend into blocks relevant to compiled mathMode / FP flags; skip large type/constant/symtab blocks.
    want_blocks = {0, 8, 10, 12, 15, 23}

    def _parse_block(bid: int, aw: int, end_bit: int, depth: int = 0) -> None:
        if depth > _LLVM_MAX_BLOCK_DEPTH:
            raise ValueError("LLVM bitcode block nesting limit exceeded")
        if aw < 1 or aw > 32:
            raise ValueError(f"Invalid abbrev width {aw}")
        abbrevs = list(global_abbrevs.get(bid, []))
        cur_blockinfo_id: int | None = None
        while reader.bitpos < end_bit:
            aid = reader.read(aw)
            if aid == 0:  # END_BLOCK
                reader.align32()
                return
            if aid == 1:  # ENTER_SUBBLOCK
                sub_id = reader.read_vbr(8)
                sub_aw = reader.read_vbr(4)
                reader.align32()
                sub_words = reader.read(32)
                sub_end = reader.bitpos + sub_words * 32
                if sub_end > end_bit:
                    raise ValueError("Subblock extends past parent block boundary")
                if sub_id in want_blocks:
                    _parse_block(sub_id, sub_aw, sub_end, depth + 1)
                reader.bitpos = sub_end
            elif aid == 2:  # DEFINE_ABBREV
                ab = _read_abbrev_def()
                if bid == 0 and cur_blockinfo_id is not None:
                    global_abbrevs.setdefault(cur_blockinfo_id, []).append(ab)
                else:
                    abbrevs.append(ab)
            elif aid == 3:  # UNABBREV_RECORD
                code = reader.read_vbr(6)
                nops = reader.read_vbr(6)
                if nops > ((reader.nbits - reader.bitpos) // 6):
                    raise ValueError("Unabbreviated record operand count exceeds remaining bitcode bits")
                ops = [reader.read_vbr(6) for _ in range(nops)]
                if bid == 0 and code == 1 and ops:  # BLOCKINFO_CODE_SETBID
                    cur_blockinfo_id = int(ops[0])
                else:
                    _handle_record(bid, code, ops)
            else:
                idx = aid - 4
                if idx < 0 or idx >= len(abbrevs):
                    raise ValueError(f"Undefined abbreviation ID {aid} in block {bid}")
                code, ops = _read_abbrev_record(abbrevs[idx])
                if bid == 0 and code == 1 and ops:
                    cur_blockinfo_id = int(ops[0])
                else:
                    _handle_record(bid, code, ops)

    _parse_block(-1, 2, reader.nbits, 0)
    strtab = b"".join(strtab_chunks)

    # Decode exact isolated function/intrinsic symbols when MODULE_CODE_FUNCTION + STRTAB are present
    fn_names: list[str] = []
    if strtab and fn_strtab_spans:
        st_len = len(strtab)
        for off, sz in fn_strtab_spans:
            if off < 0 or sz < 0 or sz > 4096 or off + sz > st_len:
                raise ValueError(
                    f"Truncated or invalid MODULE_CODE_FUNCTION STRTAB span ({off}, {sz}) for strtab_len={st_len}"
                )
            if sz == 0:
                continue  # Anonymous function declaration allowed
            raw_sym = strtab[off : off + sz]
            if not _is_valid_ascii_symbol(raw_sym):
                raise ValueError(
                    f"Invalid non-ASCII symbol bytes in MODULE_CODE_FUNCTION span ({off}, {sz})"
                )
            fn_names.append(raw_sym.decode("ascii"))

    if fn_names:
        declared_intrinsics = sorted({s for s in fn_names if s.startswith(("air.", "llvm."))})
        has_implicit_fmuladd = any(_SYM_IMPLICIT_FMULADD_RE.match(s) for s in declared_intrinsics)
        has_explicit_fma = any(_SYM_EXPLICIT_FMA_RE.match(s) for s in declared_intrinsics)
        fast_fmax_intrinsics = sorted(s for s in declared_intrinsics if _SYM_FAST_FMAX_RE.match(s))
        fast_fmin_intrinsics = sorted(s for s in declared_intrinsics if _SYM_FAST_FMIN_RE.match(s))
        fast_tanh_intrinsics = sorted(s for s in declared_intrinsics if _SYM_FAST_TANH_RE.match(s))
        fast_exp_intrinsics = sorted(s for s in declared_intrinsics if _SYM_FAST_EXP_RE.match(s))
        fast_clamp_intrinsics = sorted(s for s in declared_intrinsics if _SYM_FAST_CLAMP_RE.match(s))
        has_fast_transcendental = any(_SYM_FAST_TRANSCENDENTAL_RE.match(s) for s in declared_intrinsics)
        fp16_transcendentals = sorted(s for s in declared_intrinsics if _SYM_FP16_TRANSCENDENTAL_RE.match(s))
    else:
        # Synthetic STRTAB-only fallback (no MODULE_CODE_FUNCTION records present)
        declared_intrinsics = []
        has_implicit_fmuladd = bool(_STRTAB_IMPLICIT_FMULADD_RE.search(strtab))
        has_explicit_fma = bool(_STRTAB_EXPLICIT_FMA_RE.search(strtab))
        fast_fmax_intrinsics = sorted(
            {m.group(0).decode("ascii", errors="replace") for m in _STRTAB_FAST_FMAX_RE.finditer(strtab)}
        )
        fast_fmin_intrinsics = sorted(
            {m.group(0).decode("ascii", errors="replace") for m in _STRTAB_FAST_FMIN_RE.finditer(strtab)}
        )
        fast_tanh_intrinsics = sorted(
            {m.group(0).decode("ascii", errors="replace") for m in _STRTAB_FAST_TANH_RE.finditer(strtab)}
        )
        fast_exp_intrinsics = sorted(
            {m.group(0).decode("ascii", errors="replace") for m in _STRTAB_FAST_EXP_RE.finditer(strtab)}
        )
        fast_clamp_intrinsics = sorted(
            {m.group(0).decode("ascii", errors="replace") for m in _STRTAB_FAST_CLAMP_RE.finditer(strtab)}
        )
        has_fast_transcendental = bool(_STRTAB_FAST_TRANSCENDENTAL_RE.search(strtab))
        fp16_transcendentals = sorted(
            {m.group(0).decode("ascii", errors="replace") for m in _STRTAB_FP16_TRANSCENDENTAL_RE.finditer(strtab)}
        )

    return {
        "air_compile_flags": air_compile_flags,
        "fn_fp_attrs": fn_fp_attrs,
        "fmf_union": fmf_union,
        "binop_fmf_union": binop_fmf_union,
        "call_fmf_union": call_fmf_union,
        "fp_flagged_ops": binop_flagged_ops + call_flagged_ops,
        "fp_contract_ops": binop_contract_ops + call_contract_ops,
        "fp_reassoc_ops": binop_reassoc_ops + call_reassoc_ops,
        "binop_flagged_ops": binop_flagged_ops,
        "binop_contract_ops": binop_contract_ops,
        "binop_reassoc_ops": binop_reassoc_ops,
        "call_flagged_ops": call_flagged_ops,
        "call_contract_ops": call_contract_ops,
        "call_reassoc_ops": call_reassoc_ops,
        "has_implicit_fmuladd": has_implicit_fmuladd,
        "has_explicit_fma": has_explicit_fma,
        "has_fast_transcendental": has_fast_transcendental,
        "has_fast_fmax": bool(fast_fmax_intrinsics),
        "has_fast_fmin": bool(fast_fmin_intrinsics),
        "has_fast_tanh": bool(fast_tanh_intrinsics),
        "has_fast_exp": bool(fast_exp_intrinsics),
        "has_fast_clamp": bool(fast_clamp_intrinsics),
        "has_fp16_transcendental": bool(fp16_transcendentals),
        "fast_fmax_intrinsics": fast_fmax_intrinsics,
        "fast_fmin_intrinsics": fast_fmin_intrinsics,
        "fast_tanh_intrinsics": fast_tanh_intrinsics,
        "fast_exp_intrinsics": fast_exp_intrinsics,
        "fast_clamp_intrinsics": fast_clamp_intrinsics,
        "fp16_transcendentals": fp16_transcendentals,
        "declared_intrinsics": declared_intrinsics,
    }


def parse_air_precision_metadata(
    arch_bytes: bytes,
    *,
    msl_source: str | None = None,
) -> AirPrecisionMetadata:
    """Parse compiled Apple AIR LLVM bitcode precision flags from a serialized ``MTLBinaryArchive``.

    Inspects embedded ``__TEXT,__metallib`` LLVM bitcode (or raw ``MTLB`` / ``BC\\xc0\\xde`` bytes
    in unit tests) to report:
      - Actual compiled ``mathMode`` (``fast``, ``relaxed``, ``safe``),
      - ``air.compile.fast_math_*`` and ``air.compile.denorms_disable`` metadata,
      - Instruction-level LLVM ``FastMathFlags`` (``contract``, ``reassoc``, ``nnan``, ``ninf``,
        ``nsz``, ``arcp``, ``afn``) across FP binops (disambiguated via ``0xF0`` FP-exclusive FMF
        bits so integer ``nuw``/``nsw`` and forward-ref opcodes ``0..12`` never collide) and
        explicit ``CALL_FMF`` calls,
      - Implicit ``llvm.fmuladd`` contraction (which Metal can emit even in ``MTLMathModeSafe``
        when ``#pragma clang fp contract(off)`` is omitted), explicit ``air.fma`` /
        ``air.fast_fma`` / ``llvm.fma``, and fast transcendental intrinsics (``air.fast_exp``,
        ``air.fast_log``, trig/pow/sqrt/erf stems),
      - Source ``#pragma clang fp ...`` (including multi-clause) and ``#pragma STDC FP_CONTRACT``
        directives when ``msl_source`` is supplied, distinguishing unguarded contraction/reassoc
        from ineffective opt-out pragmas (``contraction_pragma_ineffective`` /
        ``reassoc_pragma_ineffective``).

    Fails cleanly to ``AirPrecisionMetadata(available=False)`` on empty/corrupt archives.
    """
    source_pragmas = _extract_msl_fp_pragmas(msl_source)
    bcs = _extract_metallib_bitcodes(arch_bytes)
    if not bcs:
        return AirPrecisionMetadata(available=False, source_pragmas=source_pragmas)

    air_compile_flags: set[str] = set()
    fn_fp_attrs: dict[str, str] = {}
    fmf_union = 0
    binop_fmf_union = 0
    call_fmf_union = 0
    fp_flagged_ops = 0
    fp_contract_ops = 0
    fp_reassoc_ops = 0
    binop_flagged_ops = 0
    binop_contract_ops = 0
    binop_reassoc_ops = 0
    call_flagged_ops = 0
    call_contract_ops = 0
    call_reassoc_ops = 0
    has_implicit_fmuladd = False
    has_explicit_fma = False
    has_fast_transcendental = False
    has_fast_fmax = False
    has_fast_fmin = False
    has_fast_tanh = False
    has_fast_exp = False
    has_fast_clamp = False
    has_fp16_transcendental = False
    fast_fmax_set: set[str] = set()
    fast_fmin_set: set[str] = set()
    fast_tanh_set: set[str] = set()
    fast_exp_set: set[str] = set()
    fast_clamp_set: set[str] = set()
    fp16_trans_set: set[str] = set()
    declared_set: set[str] = set()
    parsed_any = False

    for bc in bcs:
        try:
            info = _scan_air_bitcode(bc)
        except Exception:
            return AirPrecisionMetadata(available=False, source_pragmas=source_pragmas)
        parsed_any = True
        air_compile_flags.update(info["air_compile_flags"])
        for ak, av in info["fn_fp_attrs"].items():
            if fn_fp_attrs.get(ak) != "true":
                fn_fp_attrs[ak] = av
        fmf_union |= int(info["fmf_union"])
        binop_fmf_union |= int(info["binop_fmf_union"])
        call_fmf_union |= int(info["call_fmf_union"])
        fp_flagged_ops += int(info["fp_flagged_ops"])
        fp_contract_ops += int(info["fp_contract_ops"])
        fp_reassoc_ops += int(info["fp_reassoc_ops"])
        binop_flagged_ops += int(info["binop_flagged_ops"])
        binop_contract_ops += int(info["binop_contract_ops"])
        binop_reassoc_ops += int(info["binop_reassoc_ops"])
        call_flagged_ops += int(info["call_flagged_ops"])
        call_contract_ops += int(info["call_contract_ops"])
        call_reassoc_ops += int(info["call_reassoc_ops"])
        has_implicit_fmuladd = has_implicit_fmuladd or bool(info["has_implicit_fmuladd"])
        has_explicit_fma = has_explicit_fma or bool(info["has_explicit_fma"])
        has_fast_transcendental = has_fast_transcendental or bool(info["has_fast_transcendental"])
        has_fast_fmax = has_fast_fmax or bool(info["has_fast_fmax"])
        has_fast_fmin = has_fast_fmin or bool(info["has_fast_fmin"])
        has_fast_tanh = has_fast_tanh or bool(info["has_fast_tanh"])
        has_fast_exp = has_fast_exp or bool(info["has_fast_exp"])
        has_fast_clamp = has_fast_clamp or bool(info["has_fast_clamp"])
        has_fp16_transcendental = has_fp16_transcendental or bool(info["has_fp16_transcendental"])
        fast_fmax_set.update(info["fast_fmax_intrinsics"])
        fast_fmin_set.update(info["fast_fmin_intrinsics"])
        fast_tanh_set.update(info["fast_tanh_intrinsics"])
        fast_exp_set.update(info["fast_exp_intrinsics"])
        fast_clamp_set.update(info["fast_clamp_intrinsics"])
        fp16_trans_set.update(info["fp16_transcendentals"])
        declared_set.update(info["declared_intrinsics"])

    if not parsed_any:
        return AirPrecisionMetadata(available=False, source_pragmas=source_pragmas)

    fast_math_enabled: bool | None = None
    if "air.compile.fast_math_enable" in air_compile_flags:
        fast_math_enabled = True
    elif "air.compile.fast_math_disable" in air_compile_flags:
        fast_math_enabled = False

    denorms_disabled: bool | None = (
        True if "air.compile.denorms_disable" in air_compile_flags else None
    )

    fp_no_nans = bool((fmf_union & _LLVM_FMF_NO_NANS) or fn_fp_attrs.get("no-nans-fp-math") == "true")
    fp_no_infs = bool((fmf_union & _LLVM_FMF_NO_INFS) or fn_fp_attrs.get("no-infs-fp-math") == "true")
    fp_no_signed_zeros = bool(
        (fmf_union & _LLVM_FMF_NO_SIGNED_ZEROS) or fn_fp_attrs.get("no-signed-zeros-fp-math") == "true"
    )
    fp_allow_reciprocal = bool(fmf_union & _LLVM_FMF_ALLOW_RECIPROCAL)
    fp_approx_func = bool(
        (fmf_union & _LLVM_FMF_APPROX_FUNC) or fn_fp_attrs.get("approx-func-fp-math") == "true"
    )
    fp_unsafe_algebra = bool(
        (fmf_union & _LLVM_FMF_UNSAFE_ALGEBRA) or fn_fp_attrs.get("unsafe-fp-math") == "true"
    )
    fp_contract_allowed = bool((fmf_union & _LLVM_FMF_ALLOW_CONTRACT) or has_implicit_fmuladd)
    fp_reassociate_allowed = bool(fmf_union & _LLVM_FMF_ALLOW_REASSOC)

    if fast_math_enabled is True or (fp_no_nans and fp_no_infs):
        compiled_math_mode = "fast"
    elif fp_unsafe_algebra or (fp_no_signed_zeros and fp_approx_func):
        compiled_math_mode = "relaxed"
    elif fast_math_enabled is False:
        compiled_math_mode = "safe"
    else:
        compiled_math_mode = "safe" if not (fmf_union & 0xFF) else "unknown"

    flags: list[str] = [f"math:{compiled_math_mode}"]
    if fmf_union & _LLVM_FMF_ALLOW_CONTRACT:
        flags.append("contract")
    if has_implicit_fmuladd:
        flags.append("fmuladd")
    if fp_reassociate_allowed:
        flags.append("reassoc")
    if fp_no_nans:
        flags.append("nnan")
    if fp_no_infs:
        flags.append("ninf")
    if fp_no_signed_zeros:
        flags.append("nsz")
    if fp_allow_reciprocal:
        flags.append("arcp")
    if fp_approx_func:
        flags.append("afn")
    if has_fast_transcendental:
        flags.append("fast_transcendental")
    if has_fp16_transcendental:
        flags.append("fp16_transcendental")
    if has_fast_fmax:
        flags.append("fast_fmax")
    if has_fast_fmin:
        flags.append("fast_fmin")
    if has_fast_tanh:
        flags.append("fast_tanh")
    if has_fast_exp:
        flags.append("fast_exp")
    if has_fast_clamp:
        flags.append("fast_clamp")
    if has_explicit_fma:
        flags.append("explicit_fma")
    if denorms_disabled:
        flags.append("denorms_disable")

    opt_in_contract = any(
        p in ("contract(on)", "contract(fast)", "stdc_fp_contract(on)")
        for p in source_pragmas
    )
    opt_out_contract = any(
        p in ("contract(off)", "stdc_fp_contract(off)")
        for p in source_pragmas
    )
    opt_in_reassoc = "reassociate(on)" in source_pragmas
    opt_out_reassoc = "reassociate(off)" in source_pragmas

    user_binop_contract = bool((binop_fmf_union & _LLVM_FMF_ALLOW_CONTRACT) or has_implicit_fmuladd)
    user_binop_reassoc = bool(binop_fmf_union & _LLVM_FMF_ALLOW_REASSOC)
    stdlib_call_contract = bool(call_fmf_union & _LLVM_FMF_ALLOW_CONTRACT)
    stdlib_call_reassoc = bool(call_fmf_union & _LLVM_FMF_ALLOW_REASSOC)

    user_binop_ineffective = False
    stdlib_call_retained = False
    if fp_contract_allowed:
        if opt_out_contract:
            if user_binop_contract:
                flags.append("contraction_pragma_ineffective")
                user_binop_ineffective = True
            if stdlib_call_contract:
                stdlib_call_retained = True
        elif not opt_in_contract:
            flags.append("unguarded_contraction")
    if fp_reassociate_allowed:
        if opt_out_reassoc:
            if user_binop_reassoc:
                flags.append("reassoc_pragma_ineffective")
                user_binop_ineffective = True
            if stdlib_call_reassoc:
                stdlib_call_retained = True
        elif not opt_in_reassoc:
            flags.append("unguarded_reassoc")
    if user_binop_ineffective:
        flags.append("user_binop_pragma_ineffective")
    if stdlib_call_retained:
        flags.append("stdlib_call_fmf_retained")

    hints: list[str] = []
    if compiled_math_mode == "safe" and has_implicit_fmuladd and not opt_out_contract:
        flags.append("safe_mode_implicit_fmuladd")
        hints.append(
            "MTLMathModeSafe still emits implicit llvm.fmuladd without #pragma clang fp contract(off); "
            "add #pragma clang fp contract(off) for strict IEEE-754 non-contracted rounding."
        )
    if compiled_math_mode == "safe" and has_fast_fmax:
        hints.append(
            "metal::max/fmax lowers to NaN-swallowing air.fast_fmax/air.fmaxnm even under MTLMathModeSafe; "
            "use metal::precise::fmax for deterministic IEEE maxNum (still returns the non-NaN operand on a "
            "single NaN) or explicit isnan() checks when NaN propagation is required."
        )
    if compiled_math_mode == "safe" and has_fp16_transcendental:
        hints.append(
            "FP16 transcendental narrowing detected (air.*.f16); promote operand to float and call "
            "metal::precise::* before narrowing back to half for strict IEEE-754 precision."
        )
    if has_fast_tanh:
        hints.append(
            "Bare metal::tanh lowers to air.fast_tanh (which overflows exp(2x) to NaN for large |x|); "
            "use metal::precise::tanh so compiled AIR emits NaN-safe saturating air.tanh."
        )
    if compiled_math_mode == "safe" and has_fast_clamp:
        hints.append(
            "metal::clamp lowers to NaN-swallowing air.fast_clamp; use explicit bit-guarded ordered "
            "comparisons when NaN propagation is required."
        )

    # Note: Metal unconditionally emits `air.compile.denorms_disable` even under `MTLMathModeSafe`,
    # so `denorms_disabled` is reported in `flags` rather than excluding `strict_ieee`.
    if (
        compiled_math_mode == "safe"
        and not fp_contract_allowed
        and not fp_reassociate_allowed
        and not fp_no_nans
        and not fp_no_infs
        and not fp_no_signed_zeros
        and not fp_allow_reciprocal
        and not fp_approx_func
        and not fp_unsafe_algebra
        and not has_fast_transcendental
        and not has_fast_fmax
        and not has_fast_fmin
        and not has_fast_tanh
        and not has_fast_exp
        and not has_fast_clamp
        and not has_fp16_transcendental
    ):
        flags.append("strict_ieee")

    return AirPrecisionMetadata(
        available=True,
        compiled_math_mode=compiled_math_mode,
        fast_math_enabled=fast_math_enabled,
        denorms_disabled=denorms_disabled,
        fp_contract_allowed=fp_contract_allowed,
        fp_reassociate_allowed=fp_reassociate_allowed,
        fp_no_nans=fp_no_nans,
        fp_no_infs=fp_no_infs,
        fp_no_signed_zeros=fp_no_signed_zeros,
        fp_allow_reciprocal=fp_allow_reciprocal,
        fp_approx_func=fp_approx_func,
        fp_unsafe_algebra=fp_unsafe_algebra,
        has_implicit_fmuladd=has_implicit_fmuladd,
        has_explicit_fma=has_explicit_fma,
        has_fast_transcendental=has_fast_transcendental,
        has_fast_fmax=has_fast_fmax,
        has_fast_fmin=has_fast_fmin,
        has_fp16_transcendental=has_fp16_transcendental,
        fast_fmax_intrinsics=tuple(sorted(fast_fmax_set)),
        fast_fmin_intrinsics=tuple(sorted(fast_fmin_set)),
        fp16_transcendentals=tuple(sorted(fp16_trans_set)),
        declared_intrinsics=tuple(sorted(declared_set)),
        has_fast_tanh=has_fast_tanh,
        fast_tanh_intrinsics=tuple(sorted(fast_tanh_set)),
        has_fast_exp=has_fast_exp,
        fast_exp_intrinsics=tuple(sorted(fast_exp_set)),
        has_fast_clamp=has_fast_clamp,
        fast_clamp_intrinsics=tuple(sorted(fast_clamp_set)),
        fmf_mask=fmf_union,
        binop_fmf_mask=binop_fmf_union,
        call_fmf_mask=call_fmf_union,
        fp_contract_ops=fp_contract_ops,
        fp_reassoc_ops=fp_reassoc_ops,
        fp_flagged_ops=fp_flagged_ops,
        binop_contract_ops=binop_contract_ops,
        binop_reassoc_ops=binop_reassoc_ops,
        binop_flagged_ops=binop_flagged_ops,
        call_contract_ops=call_contract_ops,
        call_reassoc_ops=call_reassoc_ops,
        call_flagged_ops=call_flagged_ops,
        source_pragmas=source_pragmas,
        flags=tuple(flags),
        hints=tuple(hints),
    )


# ---------------------------------------------------------------------------
# Standalone MSL Harness Builder (Dual-Check: device + constant)
# ---------------------------------------------------------------------------

def _apply_address_space(ctype: str, *, is_out: bool, input_address_space: Literal["device", "constant"]) -> str:
    if is_out or input_address_space == "device":
        return ctype
    # Convert read-only input `const device ...` or `device const ...` -> `const constant ...`
    if re.search(r"\b(?:const\s+device|device\s+const)\b", ctype):
        return re.sub(r"\b(?:const\s+device|device\s+const)\b", "const constant", ctype, count=1)
    if re.search(r"\bdevice\b", ctype):
        return re.sub(r"\bdevice\b", "const constant", ctype, count=1)
    return ctype


def _guess_buf_type(
    name: str,
    is_out: bool,
    default_t: str,
    overrides: Mapping[str, str],
    *,
    atomic_outputs: bool = False,
    input_address_space: Literal["device", "constant"] = "device",
) -> str:
    if name in overrides:
        return _apply_address_space(overrides[name], is_out=is_out, input_address_space=input_address_space)

    if is_out:
        qual = "device "
    else:
        qual = "const constant " if input_address_space == "constant" else "const device "

    nl = name.lower()
    base_t = default_t
    if nl in (
        "params", "fused", "cl_fused", "packed", "w", "w_u32", "kw", "vw", "w_q4", "w_q3", "w_packed",
        "codes", "lhs_indices", "rhs_indices", "tile_meta", "tile_count", "tile_offsets",
        "w_gu", "w_down", "w_gate", "w_up", "sign_bits", "pal", "meta", "weights", "w_bytes",
        "k_packed", "v_packed", "k_codes", "v_codes", "b_codes", "q_codes", "e_codes", "hot_indices",
        "out_fused", "tok_ids", "pos_ids", "tiles", "doc_bounds", "n_tok_arr", "ntokarr",
        "hotmeta", "coldmeta", "metacounts", "tokidx", "slotidx", "wgu", "wd",
        "inds", "selector", "complete", "cfg", "src", "dst", "x_meta", "w_meta", "w_i4",
        "signs", "bit_packed", "codes_u32",
    ):
        base_t = "uint"
    elif nl in ("keys_u64", "keys"):
        base_t = "ulong"
    elif nl in (
        "blocks", "slots", "ends", "padding", "pad", "seq_lens", "offsets", "indices", "idx",
        "sink_lens", "hot_starts", "hot_ends", "pos", "positions", "lengths", "parent_idx",
        "slot_ids", "slot_idx", "off_b", "ring_len", "token_map", "block_ids", "cu_seqlens",
        "q_pos", "k_len", "n_blocks", "row_ids", "col_ids", "exp_ids", "expert_ids",
        "complete_per_t", "slice_cfg", "dims", "rstarts", "rends", "rhotlens", "out_idx",
        "valid_lens", "segstarts", "seglens", "owner_idx", "t", "rows_arr", "t_arr", "nblk_arr",
        "pos_arr", "inv_order", "winner", "tile_winners", "allowed", "suflens", "swainitlens",
    ):
        base_t = "int"
    elif nl in (
        "s_state", "state", "state_in", "state_out", "conv_state", "conv_out", "conv_state_in",
        "conv_state_out", "g", "beta", "decay", "scale", "scales_f32", "lse", "m_out", "l_out",
        "o_out", "o_part", "m_part", "l_part", "ml_part", "partial_o", "partial_m", "partial_l",
        "scores", "scores_out", "blk_scores", "out_f32", "y_f32", "h_diag", "alpha_grid", "w_in",
        "r_scales", "state_scales", "ef_buf", "ef_out", "out_u", "out_w", "out_qk_g", "out_head",
        "out_tail", "out_chunk_decay", "in_u", "in_w", "in_qk_g", "in_head", "in_tail",
        "in_chunk_decay", "fparams", "jensen_scale", "mu", "e0", "s_head", "c_pre", "stats",
        "ring_k", "ring_v", "ring_g", "ring_beta", "ring_u", "out_state", "q_f32", "k_f32",
        "v_f32", "s_out", "eps", "eps_arr", "inv_freq", "inv_scale", "scale_arr", "freq", "freqs",
        "mscale", "rweights", "o_sys", "lse_sys", "sinks", "acc_f32", "summary", "tile_scores",
        "om_cvp", "om_ev", "alphas", "logits", "shared_gate", "gates",
    ):
        base_t = "float"
    elif nl in ("r_haar_f16", "r_eff_f16"):
        base_t = "half"
    elif nl in (
        "s_i8", "state_i8", "state_q", "state_q_out", "state_codes_in", "state_codes_out",
        "k_i8", "v_i8", "k_q", "v_q", "q_i8", "x_q", "w_q", "w_i8",
    ):
        base_t = "int8_t"
    elif nl in (
        "s_ef", "ef_u8", "ef_in", "ef_q", "state_ef", "state_ef_out", "state_ef_in",
        "codes_u8", "packed_u8",
    ):
        base_t = "ushort"
    elif nl in ("flags", "w_u8", "sgu", "bgu", "sd", "bd"):
        base_t = "uchar"
    elif nl in ("pal_dev", "pal_h2", "lut_h2"):
        base_t = "half2"
    elif nl in ("k_sink_bf16", "v_sink_bf16", "k_hot_bf16", "v_hot_bf16", "ksink", "vsink", "khot", "vhot"):
        base_t = "bfloat16_t"

    if is_out and atomic_outputs:
        return f"{qual}atomic<{base_t}>*"
    return f"{qual}{base_t}*"


def build_standalone_msl(
    func_name: str,
    header: str,
    source: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
    *,
    t_metal: str = "bfloat16_t",
    template_defs: Mapping[str, str] | None = None,
    buf_overrides: Mapping[str, str] | None = None,
    atomic_outputs: bool = False,
    input_address_space: Literal["device", "constant"] = "device",
) -> str:
    """Wrap an ``mx.fast.metal_kernel`` body into standalone compilable MSL.

    Set ``input_address_space="constant"`` to simulate MLX's ``<= 4 KiB`` constant-buffer
    promotion and catch ``const device T*`` pointer-binding bugs at compile time.
    """
    overrides = buf_overrides or {}
    hdr = header or ""
    if "#include <metal_stdlib>" not in hdr:
        hdr = (
            "#include <metal_stdlib>\n"
            "#include <metal_simdgroup>\n"
            "#include <metal_simdgroup_matrix>\n"
            "using namespace metal;\n"
            + hdr
        )
    if "using bfloat16_t = bfloat;" not in hdr:
        if "using namespace metal;" in hdr:
            hdr = hdr.replace(
                "using namespace metal;",
                "using namespace metal;\nusing bfloat16_t = bfloat;",
                1,
            )
        else:
            hdr += "\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
    if re.search(r"\blog1p\s*\(", source) and "log1p(" not in hdr:
        hdr = hdr.rstrip() + "\n" + KAHAN_LOG1P_MSL

    tlines: list[str] = []
    if re.search(r"\bT\b", source) and (not template_defs or "T" not in template_defs) and "T" not in input_names:
        tlines.append(f"using T = {t_metal};")
    for k, v in (template_defs or {}).items():
        if k in _TYPE_TEMPLATE_KEYS:
            tlines.append(f"using {k} = {v};")
        else:
            tlines.append(f"constant constexpr auto {k} = {v};")

    params: list[str] = []
    bidx = 0
    for nm in input_names:
        ct = _guess_buf_type(
            nm,
            False,
            t_metal,
            overrides,
            atomic_outputs=False,
            input_address_space=input_address_space,
        )
        params.append(f"    {ct} {nm} [[buffer({bidx})]]")
        bidx += 1
    for nm in output_names:
        ct = _guess_buf_type(
            nm,
            True,
            t_metal,
            overrides,
            atomic_outputs=atomic_outputs,
            input_address_space="device",
        )
        params.append(f"    {ct} {nm} [[buffer({bidx})]]")
        bidx += 1

    # MLX only synthesizes `*_shape`, `*_strides`, and `*_ndim` metadata parameters for inputs (never outputs).
    for nm in input_names:
        if re.search(rf"\b{re.escape(nm)}_shape\b", source):
            params.append(f"    const constant int* {nm}_shape [[buffer({bidx})]]")
            bidx += 1
        if re.search(rf"\b{re.escape(nm)}_strides\b", source):
            params.append(f"    const constant int64_t* {nm}_strides [[buffer({bidx})]]")
            bidx += 1
        if re.search(rf"\b{re.escape(nm)}_ndim\b", source):
            params.append(f"    const constant int& {nm}_ndim [[buffer({bidx})]]")
            bidx += 1

    for aname, atype, metal_attr in _BUILTIN_ATTRS:
        if re.search(rf"\b{aname}\b", source):
            params.append(f"    {atype} {aname} [[{metal_attr}]]")

    return (
        hdr
        + "\n"
        + "\n".join(tlines)
        + f"\nkernel void {func_name}(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + source
        + "\n}\n"
    )


def _extract_concise_error(err: str, max_lines: int = 3, max_chars: int = 320) -> str:
    lines = [ln.strip() for ln in (err or "").splitlines() if "error:" in ln]
    if not lines:
        lines = [ln.strip() for ln in (err or "").splitlines() if ln.strip()]
    return " | ".join(lines[:max_lines])[:max_chars]


def _gpu_gen_meets(host_gen: str, min_gen: str | None) -> bool:
    if min_gen is None:
        return True
    h_ord = _GPU_GEN_ORDER.get(host_gen, 0)
    m_ord = _GPU_GEN_ORDER.get(min_gen, 999)
    return h_ord >= m_ord


def _needs_metal4_lang_version(msl_source: str) -> bool:
    return (
        "<MetalPerformancePrimitives/" in msl_source
        or "<metal_tensor>" in msl_source
        or "mpp::" in msl_source
    )


def _rewrite_raw_msl_signature_to_constant(msl_source: str, func_name: str | None = None) -> str | None:
    """Rewrite read-only ``const device`` / ``device const`` kernel parameters to ``const constant``.

    Uses balanced-parenthesis scanning (handling ``[[buffer(N)]]`` and comments) so all
    parameters in the kernel signature are rewritten, never truncating at ``buffer(0)``.
    """
    m_hdr = None
    if func_name:
        m_hdr = re.search(
            rf"(?:kernel|\[\[\s*kernel\s*\]\])\s+void\s+{re.escape(func_name)}\s*\(",
            msl_source,
        )
    if m_hdr is None:
        m_hdr = re.search(r"(?:kernel|\[\[\s*kernel\s*\]\])\s+void\s+\w+\s*\(", msl_source)
    if m_hdr is None:
        return None

    sig_start = m_hdr.end()
    depth = 1
    i = sig_start
    n = len(msl_source)
    while i < n and depth > 0:
        ch = msl_source[i]
        if ch == "/" and i + 1 < n and msl_source[i + 1] == "/":
            nl = msl_source.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and msl_source[i + 1] == "*":
            end_blk = msl_source.find("*/", i + 2)
            i = n if end_blk == -1 else end_blk + 2
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if msl_source[i] == "\\":
                    i += 2
                    continue
                if msl_source[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1

    if depth != 0:
        return None
    sig_end = i
    sig_text = msl_source[sig_start:sig_end]
    if not re.search(r"\b(?:const\s+device|device\s+const)\b", sig_text):
        return None
    sig_const = re.sub(r"\b(?:const\s+device|device\s+const)\b", "const constant", sig_text)
    return msl_source[:sig_start] + sig_const + msl_source[sig_end:]


def compile_and_inspect_msl(
    msl_source: str,
    func_name: str,
    *,
    key: str | None = None,
    package: str = "synthetic",
    module: str = "synthetic",
    label: str | None = None,
    math_mode: str = "fast",
    const_msl_source: str | None = None,
    hot_path: str = "",
    is_hot_path: bool = True,
    precision_contract: str | Sequence[str] | None = None,
) -> KernelAuditResult:
    """Compile raw standalone MSL, parse Mach-O Field-14 spill & AIR precision flags, and optionally check constant-buffer binding."""
    norm_contract = normalize_precision_contract(precision_contract)
    bridge = _get_bridge()
    eff_key = key or f"{module}::{func_name}"
    eff_label = label or func_name
    needs_m4 = _needs_metal4_lang_version(msl_source)
    if needs_m4 and not bridge.host_info().supports_metal4:
        return KernelAuditResult(
            key=eff_key,
            package=package,
            module=module,
            label=eff_label,
            status="compile_error",
            compile_ok=False,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            compile_error="Metal 4 language features require a Metal 4 capable host (macOS 26+)",
            hot_path=hot_path,
            is_hot_path=is_hot_path,
            math_mode=math_mode,
            precision_contract=norm_contract,
        )
    lang_ver = _MTL_LANG_VERSION_4_0 if needs_m4 else None

    comp = bridge.compile_to_archive(msl_source, func_name, math_mode=math_mode, language_version=lang_ver)
    if not comp.get("ok"):
        return KernelAuditResult(
            key=eff_key,
            package=package,
            module=module,
            label=eff_label,
            status="compile_error",
            compile_ok=False,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            compile_error=_extract_concise_error(str(comp.get("error", ""))),
            hot_path=hot_path,
            is_hot_path=is_hot_path,
            math_mode=math_mode,
            precision_contract=norm_contract,
        )

    meta = parse_agx_binary_metadata(comp["archive_bytes"])
    precision = parse_air_precision_metadata(comp["archive_bytes"], msl_source=msl_source)
    if meta.stack_spill_bytes is None:
        return KernelAuditResult(
            key=eff_key,
            package=package,
            module=module,
            label=eff_label,
            status="parse_error",
            compile_ok=True,
            spill_bytes=None,
            tg_sram_bytes=int(comp["tg_sram_bytes"]),
            max_threads=int(comp["max_threads"]),
            thread_execution_width=int(comp["thread_execution_width"]),
            text_bytes=meta.text_bytes,
            const_device_violation=False,
            compile_error="AGX Mach-O __GPU_METADATA,__compute section missing or corrupt in serialized archive",
            hot_path=hot_path,
            is_hot_path=is_hot_path,
            math_mode=math_mode,
            compiled_math_mode=precision.compiled_math_mode if precision.available else None,
            precision_flags=precision.flags,
            precision_audit=precision,
            precision_contract=norm_contract,
        )

    const_violation = False
    const_err: str | None = None
    if const_msl_source is not None:
        c_ok, c_raw_err = bridge.check_frontend(
            const_msl_source, math_mode=math_mode, language_version=lang_ver
        )
        # Because `msl_source` already compiled cleanly with `device` inputs, ANY failure
        # when read-only inputs are promoted to `const constant` is a const-device violation.
        if not c_ok:
            const_violation = True
            const_err = _extract_concise_error(c_raw_err, max_lines=2, max_chars=240) or "const constant compile failure"

    hw_adv = analyze_kernel_hw_advisories(
        msl_source,
        spill_bytes=int(meta.stack_spill_bytes),
        text_bytes=meta.text_bytes,
        declared_intrinsics=precision.declared_intrinsics if precision.available else (),
        gpu_generation=bridge.host_info().gpu_generation,
    )

    return KernelAuditResult(
        key=eff_key,
        package=package,
        module=module,
        label=eff_label,
        status="ok",
        compile_ok=True,
        spill_bytes=int(meta.stack_spill_bytes),
        tg_sram_bytes=int(comp["tg_sram_bytes"]),
        max_threads=int(comp["max_threads"]),
        thread_execution_width=int(comp["thread_execution_width"]),
        text_bytes=meta.text_bytes,
        const_device_violation=const_violation,
        const_device_error=const_err,
        hot_path=hot_path,
        is_hot_path=is_hot_path,
        math_mode=math_mode,
        compiled_math_mode=precision.compiled_math_mode if precision.available else None,
        precision_flags=precision.flags,
        precision_audit=precision,
        precision_contract=norm_contract,
        hw_advisories=hw_adv,
    )


def audit_kernel_spec(
    spec: KernelAuditSpec,
    *,
    host_info: HostMetalInfo | None = None,
    precision_contract: str | Sequence[str] | None = None,
) -> KernelAuditResult:
    """Compile and dual-check a single ``KernelAuditSpec`` on CPU."""
    norm_contract = normalize_precision_contract(
        tuple(spec.precision_contract) + normalize_precision_contract(precision_contract)
    )
    if spec.capture_error:
        return KernelAuditResult(
            key=spec.key,
            package=spec.package,
            module=spec.module,
            label=spec.label,
            status="capture_error",
            compile_ok=False,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            compile_error=spec.capture_error,
            hot_path=spec.hot_path,
            is_hot_path=spec.is_hot_path,
            math_mode=spec.math_mode,
            precision_contract=norm_contract,
        )

    info = host_info or detect_host_metal_info()
    if not _gpu_gen_meets(info.gpu_generation, spec.min_gpu_generation):
        return KernelAuditResult(
            key=spec.key,
            package=spec.package,
            module=spec.module,
            label=spec.label,
            status="skipped",
            compile_ok=True,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            skip_reason=f"requires_{spec.min_gpu_generation} (host={info.gpu_generation})",
            hot_path=spec.hot_path,
            is_hot_path=spec.is_hot_path,
            math_mode=spec.math_mode,
            precision_contract=norm_contract,
        )
    if spec.requires_metal4 and not info.supports_metal4:
        return KernelAuditResult(
            key=spec.key,
            package=spec.package,
            module=spec.module,
            label=spec.label,
            status="skipped",
            compile_ok=True,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            skip_reason="requires_metal4",
            hot_path=spec.hot_path,
            is_hot_path=spec.is_hot_path,
            math_mode=spec.math_mode,
            precision_contract=norm_contract,
        )

    fn = spec.func_name or re.sub(r"[^A-Za-z0-9_]", "_", spec.label)
    if not fn or fn[0].isdigit():
        fn = f"k_{fn}"

    if spec.raw_msl is not None:
        msl_dev = spec.raw_msl
        msl_const = (
            _rewrite_raw_msl_signature_to_constant(msl_dev, func_name=fn)
            if spec.check_const_device
            else None
        )
    else:
        msl_dev = build_standalone_msl(
            fn,
            spec.header,
            spec.source,
            spec.input_names,
            spec.output_names,
            t_metal=spec.t_metal,
            template_defs=spec.template_defs,
            buf_overrides=spec.buf_overrides,
            atomic_outputs=spec.atomic_outputs,
            input_address_space="device",
        )
        msl_const = (
            build_standalone_msl(
                fn,
                spec.header,
                spec.source,
                spec.input_names,
                spec.output_names,
                t_metal=spec.t_metal,
                template_defs=spec.template_defs,
                buf_overrides=spec.buf_overrides,
                atomic_outputs=spec.atomic_outputs,
                input_address_space="constant",
            )
            if (spec.check_const_device and len(spec.input_names) > 0)
            else None
        )

    return compile_and_inspect_msl(
        msl_dev,
        fn,
        key=spec.key,
        package=spec.package,
        module=spec.module,
        label=spec.label,
        math_mode=spec.math_mode,
        const_msl_source=msl_const,
        hot_path=spec.hot_path,
        is_hot_path=spec.is_hot_path,
        precision_contract=norm_contract,
    )


def audit_kernel_specs(
    specs: Sequence[KernelAuditSpec],
    *,
    max_workers: int = 8,
    host_info: HostMetalInfo | None = None,
    precision_contracts: Mapping[str, str | Sequence[str]] | None = None,
) -> list[KernelAuditResult]:
    """Audit a batch of ``KernelAuditSpec``s in parallel on CPU threads."""
    c_map: dict[str, tuple[str, ...]] = {
        str(k): normalize_precision_contract(v) for k, v in (precision_contracts or {}).items()
    }
    info = host_info or detect_host_metal_info()
    # Pre-initialize singleton Metal bridge before fanning out threads
    if any(
        s.capture_error is None
        and _gpu_gen_meets(info.gpu_generation, s.min_gpu_generation)
        and (not s.requires_metal4 or info.supports_metal4)
        for s in specs
    ):
        _get_bridge()

    workers = max(1, int(max_workers))
    if workers == 1 or len(specs) <= 1:
        return [audit_kernel_spec(s, host_info=info, precision_contract=c_map.get(s.key)) for s in specs]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(
            ex.map(lambda s: audit_kernel_spec(s, host_info=info, precision_contract=c_map.get(s.key)), specs)
        )


# ---------------------------------------------------------------------------
# Static AST Module & Function-Level Builder Coverage Discovery
# ---------------------------------------------------------------------------

_COLLECTOR_AST_CACHE: tuple[tuple[int, int], dict[str, tuple[frozenset[str], bool]]] | None = None


def _analyze_python_metal_kernel_ast(py_path: Path) -> tuple[tuple[str, ...], dict[str, set[str]]]:
    """AST-scan one Python file for all ``*.metal_kernel`` / ``metal_kernel`` builders and intra-module calls."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    builders: set[str] = set()
    call_graph: dict[str, set[str]] = {}

    def _visit(node: ast.AST, scope: list[str], top_callable: str | None) -> None:
        cur_scope = scope
        cur_top = top_callable
        if isinstance(node, ast.ClassDef):
            cur_scope = scope + [node.name]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cur_scope = scope + [node.name]
            if cur_top is None:
                cur_top = ".".join(cur_scope)
        owner = cur_top if cur_top is not None else "<module>"
        if isinstance(node, ast.Call):
            callee: str | None = None
            if isinstance(node.func, ast.Attribute):
                callee = node.func.attr
            elif isinstance(node.func, ast.Name):
                callee = node.func.id
            if callee == "metal_kernel":
                builders.add(owner)
            elif callee is not None:
                call_graph.setdefault(owner, set()).add(callee)
        for child in ast.iter_child_nodes(node):
            _visit(child, cur_scope, cur_top)

    _visit(tree, [], None)
    return tuple(sorted(builders)), call_graph


def _get_collector_ast_refs() -> dict[str, tuple[frozenset[str], bool]]:
    """Parse ``spill_guard.py`` AST to extract symbols referenced by each ``_collect_*`` function."""
    global _COLLECTOR_AST_CACHE
    sg_path = Path(__file__).resolve()
    st = sg_path.stat()
    sig = (st.st_mtime_ns, st.st_size)
    if _COLLECTOR_AST_CACHE is not None and _COLLECTOR_AST_CACHE[0] == sig:
        return _COLLECTOR_AST_CACHE[1]

    tree = ast.parse(sg_path.read_text(encoding="utf-8"), filename=str(sg_path))
    out: dict[str, tuple[frozenset[str], bool]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_collect_"):
            refs: set[str] = set()
            cap_import = False
            for child in ast.walk(node):
                if isinstance(child, ast.Attribute):
                    refs.add(child.attr)
                elif isinstance(child, ast.Name):
                    refs.add(child.id)
                    if child.id == "_capture_module_import_kernels":
                        cap_import = True
            out[node.name] = (frozenset(refs), cap_import)
    _COLLECTOR_AST_CACHE = (sig, out)
    return out


def _scan_metal_kernel_builders_with_graphs(
    repo_root: Path,
    packages: Sequence[str] | None = None,
) -> dict[str, tuple[str, tuple[str, ...], dict[str, set[str]]]]:
    pkgs_root = Path(repo_root) / "packages"
    if not pkgs_root.is_dir():
        return {}
    pkg_filter = set(packages) if packages else None
    found: dict[str, tuple[str, tuple[str, ...], dict[str, set[str]]]] = {}

    for pkg_dir in sorted(pkgs_root.iterdir()):
        if not pkg_dir.is_dir():
            continue
        pkg_name = pkg_dir.name
        if pkg_filter is not None and pkg_name not in pkg_filter:
            continue
        src_root = pkg_dir / "src"
        if not src_root.is_dir():
            continue
        for py_path in sorted(src_root.rglob("*.py")):
            rel = py_path.relative_to(src_root)
            mod_parts = list(rel.with_suffix("").parts)
            if mod_parts and mod_parts[-1] == "__init__":
                mod_parts = mod_parts[:-1]
            mod_name = ".".join(mod_parts)
            if mod_name == "fast_shared.spill_guard":
                continue
            builders, call_graph = _analyze_python_metal_kernel_ast(py_path)
            if builders:
                found[mod_name] = (pkg_name, builders, call_graph)
    return found


def discover_metal_kernel_builders(
    repo_root: Path,
    packages: Sequence[str] | None = None,
) -> dict[str, tuple[str, tuple[str, ...]]]:
    """AST-scan ``packages/*/src/**/*.py`` for every ``*.metal_kernel(...)`` builder function.

    Returns mapping ``{importable_module_name: (package_dir_name, sorted_builder_names)}``.
    """
    scanned = _scan_metal_kernel_builders_with_graphs(repo_root, packages=packages)
    return {mod: (pkg, builders) for mod, (pkg, builders, _cg) in scanned.items()}


def discover_metal_kernel_modules(
    repo_root: Path,
    packages: Sequence[str] | None = None,
) -> dict[str, str]:
    """AST-scan ``packages/*/src/**/*.py`` for modules calling ``*.metal_kernel(...)``.

    Returns mapping ``{importable_module_name: package_dir_name}``.
    """
    builders = discover_metal_kernel_builders(repo_root, packages=packages)
    return {mod: pkg for mod, (pkg, _b) in builders.items()}


def _expand_vpack_submodules(reg: set[str]) -> None:
    if "fast_search.vpack" in reg:
        reg.update(
            f"fast_search.codecs.{codec}"
            for codec in ("e8", "e8_metal", "grouped9", "gw1b", "l5", "packed10", "pq4d")
        )
        reg.add("fast_search.backends.ivf_metal")


def check_registry_coverage(
    repo_root: Path,
    packages: Sequence[str] | None = None,
    registered_modules: Mapping[str, Any] | Sequence[str] | None = None,
    *,
    check_builders: bool = True,
) -> list[str]:
    """Return sorted list of ``metal_kernel`` modules and builder functions missing from ``spill_guard``.

    Unregistered modules are reported as ``"<module>"``. For registered modules (when
    ``check_builders=True`` and ``registered_modules`` maps to ``MODULE_COLLECTORS``), every
    AST-discovered ``metal_kernel`` builder function not reachable from its collector's AST is
    reported as ``"<module>:<builder>"``.
    """
    scanned = _scan_metal_kernel_builders_with_graphs(repo_root, packages=packages)
    use_default_collectors = registered_modules is None
    reg = set(MODULE_COLLECTORS.keys() if use_default_collectors else registered_modules)
    _expand_vpack_submodules(reg)

    missing: list[str] = []
    mod_to_collector: dict[str, str] = {}
    if check_builders and use_default_collectors:
        for mod_name, (_pkg, col_fn) in MODULE_COLLECTORS.items():
            mod_to_collector[mod_name] = col_fn.__name__
        if "fast_search.vpack" in mod_to_collector:
            vp_col = mod_to_collector["fast_search.vpack"]
            for codec in ("e8", "e8_metal", "grouped9", "gw1b", "l5", "packed10", "pq4d"):
                mod_to_collector[f"fast_search.codecs.{codec}"] = vp_col
            mod_to_collector["fast_search.backends.ivf_metal"] = vp_col
        collector_refs = _get_collector_ast_refs()
    else:
        collector_refs = {}

    for mod_name in sorted(scanned.keys()):
        if mod_name not in reg:
            missing.append(mod_name)
            continue
        if not (check_builders and use_default_collectors):
            continue
        _pkg, builders, call_graph = scanned[mod_name]
        col_name = mod_to_collector.get(mod_name)
        if col_name is None:
            continue
        refs, cap_import = collector_refs.get(col_name, (frozenset(), False))
        seeds = set(refs)
        if cap_import:
            seeds.add("<module>")
        visited = set(seeds)
        q: deque[str] = deque(seeds)
        while q:
            cur = q.popleft()
            for nxt in call_graph.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        for bname in builders:
            leaf = bname.split(".")[-1]
            if bname not in visited and leaf not in visited:
                missing.append(f"{mod_name}:{bname}")
    return sorted(missing)


# ---------------------------------------------------------------------------
# Lazy-MLX Kernel Capture Harness (Zero GPU Execution)
# ---------------------------------------------------------------------------

class _CaptureStop(Exception):
    """Internal sentinel raised by kernel stubs to halt build+launch wrappers before GPU dispatch."""


class _CapturedKernelStub:
    """Stub returned by monkeypatched ``mx.fast.metal_kernel``; halts any invocation attempt."""

    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise _CaptureStop()


def _has_cache_clear(obj: Any) -> bool:
    """Return True if ``obj`` has a real ``cache_clear`` method without invoking ``__getattr__`` hooks."""
    obj_t = type(obj)
    if issubclass(obj_t, types.ModuleType):
        return False
    try:
        cls_attr = getattr(obj_t, "cache_clear", None)
        if callable(cls_attr):
            return True
        inst_dict = object.__getattribute__(obj, "__dict__")
    except Exception:
        return False
    return isinstance(inst_dict, dict) and callable(inst_dict.get("cache_clear"))


def _contains_stub(obj: Any, _seen: set[int] | None = None, _depth: int = 0) -> bool:
    """Return True if ``obj`` is or transitively contains a ``_CapturedKernelStub``."""
    obj_t = type(obj)
    if obj_t is _CapturedKernelStub:
        return True
    if _depth > 6 or obj is None or obj_t in (str, bytes, int, float, bool, type, types.ModuleType) or issubclass(obj_t, (type, types.ModuleType)):
        return False
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return False
    _seen.add(oid)
    if issubclass(obj_t, dict):
        try:
            items = list(obj.items())
        except Exception:
            return False
        return any(
            _contains_stub(k, _seen, _depth + 1) or _contains_stub(v, _seen, _depth + 1)
            for k, v in items
        )
    if obj_t in (list, tuple, set, frozenset):
        return any(_contains_stub(item, _seen, _depth + 1) for item in obj)
    if _has_cache_clear(obj):
        try:
            wrapped = object.__getattribute__(obj, "__wrapped__")
        except Exception:
            wrapped = None
        for ref in gc.get_referents(obj):
            if ref is wrapped:
                continue
            if _contains_stub(ref, _seen, _depth + 1):
                return True
    if obj_t is types.FunctionType:
        closure = obj.__closure__
        if isinstance(closure, tuple):
            for cell in closure:
                try:
                    if _contains_stub(cell.cell_contents, _seen, _depth + 1):
                        return True
                except ValueError:
                    pass
    return False


def _is_kernel_cache_attr(attr: str, obj: Any) -> bool:
    """Identify module-level kernel cache dicts, singletons, tuples, and ops dicts."""
    if attr.startswith("__"):
        return False
    if (
        _has_cache_clear(obj)
        or inspect.isroutine(obj)
        or inspect.ismodule(obj)
        or type(obj).__name__ == "_gc_func"
        or isinstance(obj, (type, str, bytes, int, float, bool))
    ):
        return False
    upper = attr.upper()
    if isinstance(obj, dict):
        if upper.endswith(("_HEADER_CACHE", "_NP_CACHE", "_LUTS_CACHE", "_TABLES_CACHE", "_CAP_CACHE", "_NAX_CACHE")):
            return False
        if upper.endswith(("_KERNELS", "_KERNEL_CACHE", "_CACHE", "_OPS")) or upper.startswith("_KERN_"):
            if obj and all(isinstance(v, (str, int, float, bool)) for v in obj.values()):
                return False
            return True
        return False
    # Singleton / tuple / Optional kernel cache globals (e.g. _KERN_NOBIAS, _ARGMAX_CONF_KERNEL,
    # _FUSED_PRE_KERN, _METAL_KERNELS, _RESIDUAL_CLAMP_OPS, _E8_ENC_KERNEL, etc.)
    return upper.endswith(("_KERNEL", "_KERN", "_KERNELS", "_KERNEL_CACHE", "_OPS")) or upper.startswith("_KERN_")


def _snapshot_and_clear_module_caches(mod: Any) -> list[tuple[str, str, Any]]:
    """Save module-level kernel caches before capture and clear them so builders rebuild."""
    saved: list[tuple[str, str, Any]] = []
    for attr, obj in list(vars(mod).items()):
        if attr.startswith("__"):
            continue
        if _has_cache_clear(obj):
            try:
                obj.cache_clear()
            except Exception:
                pass
            continue
        if _is_kernel_cache_attr(attr, obj):
            # Optional[dict] singleton caches like `_RESIDUAL_CLAMP_OPS` / `_RMS_NORM_OPS`
            # check `if _X_OPS is not None: return _X_OPS` — reset the module attribute to None
            # rather than mutating the dict in place so callers keep their dict reference and
            # the builder cleanly rebuilds under the capture monkeypatch.
            if isinstance(obj, dict) and not attr.upper().endswith("_OPS"):
                saved.append(("dict", attr, dict(obj)))
                obj.clear()
            else:
                saved.append(("attr", attr, obj))
                setattr(mod, attr, None)
    return saved


def _scrub_module_stubs(mod: Any) -> None:
    """Remove any ``_CapturedKernelStub`` references left in module globals or caches."""
    for attr, obj in list(vars(mod).items()):
        if attr.startswith("__"):
            continue
        if _has_cache_clear(obj):
            try:
                obj.cache_clear()
            except Exception:
                pass
            continue
        if isinstance(obj, _CapturedKernelStub):
            setattr(mod, attr, None)
        elif isinstance(obj, dict):
            bad_keys = [k for k, v in obj.items() if _contains_stub(k) or _contains_stub(v)]
            for k in bad_keys:
                obj.pop(k, None)
        elif isinstance(obj, list):
            if any(_contains_stub(item) for item in obj):
                obj[:] = [item for item in obj if not _contains_stub(item)]
        elif isinstance(obj, set):
            bad_items = [item for item in obj if _contains_stub(item)]
            for item in bad_items:
                obj.discard(item)
        elif isinstance(obj, tuple) and _contains_stub(obj):
            setattr(mod, attr, None)
        elif _contains_stub(obj):
            setattr(mod, attr, None)


def _restore_and_scrub_module(mod: Any, saved: Sequence[tuple[str, str, Any]]) -> None:
    """Restore snapshotted pre-capture caches and scrub any leaked ``_CapturedKernelStub`` refs."""
    for kind, attr, orig_val in saved:
        if kind == "dict":
            cur = getattr(mod, attr, None)
            if isinstance(cur, dict):
                cur.clear()
                cur.update(orig_val)
            else:
                setattr(mod, attr, dict(orig_val))
        else:
            setattr(mod, attr, orig_val)
    _scrub_module_stubs(mod)


def find_captured_stub_leaks(modules: Mapping[str, Any] | None = None) -> list[str]:
    """Scan loaded modules and report any attribute still holding a ``_CapturedKernelStub``."""
    mods = sys.modules if modules is None else modules
    leaks: list[str] = []
    for mod_name, mod in list(mods.items()):
        if mod is None or mod_name == __name__:
            continue
        try:
            mod_vars = vars(mod)
        except TypeError:
            continue
        for attr, obj in list(mod_vars.items()):
            if attr.startswith("__"):
                continue
            if _contains_stub(obj):
                leaks.append(f"{mod_name}.{attr}")
    return sorted(leaks)


def _scrub_sys_modules_stubs() -> None:
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name == __name__:
            continue
        try:
            mod_vars = vars(mod)
        except TypeError:
            continue
        for attr, obj in list(mod_vars.items()):
            if attr.startswith("__"):
                continue
            if _contains_stub(obj):
                _scrub_module_stubs(mod)
                break


def _extract_math_mode(compile_options: Any) -> str:
    if isinstance(compile_options, Mapping):
        mm = str(compile_options.get("math_mode", "fast")).lower()
        if mm in _MTL_MATH_MODE:
            return mm
    return "fast"


def _capture_kernels(
    fn_call: Callable[[], Any],
    *,
    stop_after: int | None = None,
) -> list[dict[str, Any]]:
    """Invoke ``fn_call`` with ``mx.fast.metal_kernel`` monkeypatched to capture MSL specs."""
    import mlx.core as mx  # noqa: PLC0415  (lazy import only inside kernel discovery)

    captured: list[dict[str, Any]] = []
    orig = mx.fast.metal_kernel

    def _cap(
        name: str,
        input_names: Sequence[str],
        output_names: Sequence[str],
        source: str,
        header: str = "",
        ensure_row_contiguous: bool = True,
        atomic_outputs: bool = False,
        compile_options: Any = None,
    ) -> Any:
        del ensure_row_contiguous
        rec = {
            "name": str(name),
            "header": str(header or ""),
            "source": str(source or ""),
            "input_names": tuple(str(x) for x in input_names),
            "output_names": tuple(str(x) for x in output_names),
            "atomic_outputs": bool(atomic_outputs),
            "math_mode": _extract_math_mode(compile_options),
        }
        captured.append(rec)
        if stop_after is not None and len(captured) >= stop_after:
            raise _CaptureStop()
        return _CapturedKernelStub(rec)

    mx.fast.metal_kernel = _cap  # type: ignore[assignment]
    try:
        try:
            fn_call()
        except _CaptureStop:
            pass
    finally:
        mx.fast.metal_kernel = orig
    return captured


def _capture_module_import_kernels(module_name: str, file_path: Path) -> list[dict[str, Any]]:
    """Execute a module in an isolated temporary module namespace to capture top-level kernels."""
    def _load() -> None:
        if "." in module_name:
            pkg, leaf = module_name.rsplit(".", 1)
            tmp_name = f"{pkg}._spill_guard_iso_{leaf}"
        else:
            tmp_name = f"_spill_guard_iso_{module_name}"
        spec = importlib.util.spec_from_file_location(tmp_name, str(file_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load module spec for {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[tmp_name] = mod
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop(tmp_name, None)

    return _capture_kernels(_load)


def _ensure_repo_src_on_path(repo_root: Path) -> None:
    pkgs_root = Path(repo_root) / "packages"
    if not pkgs_root.is_dir():
        return
    for pkg_dir in sorted(pkgs_root.iterdir()):
        src_dir = pkg_dir / "src"
        if src_dir.is_dir():
            s = str(src_dir)
            if s not in sys.path:
                sys.path.insert(0, s)


class BaselineLoosenError(ValueError):
    """Raised when ``--update-baseline`` would loosen an existing architecture's spill or const-device ratchet."""

    def __init__(self, violations: Sequence[Mapping[str, Any]], *, gpu_generation: str) -> None:
        self.violations: list[dict[str, Any]] = [dict(v) for v in violations]
        self.gpu_generation: str = str(gpu_generation)
        lines = [
            f"Refusing to loosen existing '{self.gpu_generation}' baseline for {len(self.violations)} kernel(s) "
            "(shrink-only ratchet; pass --allow-loosen --loosen-reason '<justification>' only when fixing the root cause is impossible):"
        ]
        for v in self.violations:
            kind = v.get("kind", "loosen")
            key = v.get("key", "<unknown>")
            if kind in ("spill_loosen", "new_spilling_kernel"):
                lines.append(
                    f"  - [{kind}] {key}: {v['old_spill_bytes']} B -> {v['new_spill_bytes']} B (+{v['delta_bytes']} B)"
                )
            elif kind in ("const_device_loosen", "new_const_device_violation"):
                lines.append(
                    f"  - [{kind}] {key}: const_device_violation False -> True ({v.get('error', '')})"
                )
            else:
                lines.append(f"  - [{kind}] {key}: {v.get('error', v.get('detail', ''))}")
        super().__init__("\n".join(lines))


class _CollectorCtx:
    """Helper context passed to each registered module collector."""

    def __init__(self, repo_root: Path, package: str, module: str) -> None:
        self.repo_root = Path(repo_root)
        self.package = package
        self.module = module
        self.specs: list[KernelAuditSpec] = []
        self._seen_keys: set[str] = set()

    def _append_spec(self, spec: KernelAuditSpec) -> None:
        if spec.key in self._seen_keys:
            raise ValueError(f"Duplicate kernel audit key emitted by collector: {spec.key}")
        spec.precision_contract = normalize_precision_contract(
            tuple(spec.precision_contract) + DEFAULT_REPO_PRECISION_CONTRACTS
        )
        self._seen_keys.add(spec.key)
        self.specs.append(spec)

    @staticmethod
    def _normalize_hot_path(hot_path: str | bool, is_hot_path: bool | None) -> tuple[str, bool]:
        if isinstance(hot_path, bool):
            return ("", hot_path if is_hot_path is None else bool(is_hot_path))
        return (str(hot_path), True if is_hot_path is None else bool(is_hot_path))

    def add_captured(
        self,
        label: str,
        rec: Mapping[str, Any],
        *,
        hot_path: str | bool = "",
        is_hot_path: bool | None = None,
        t_metal: str = "bfloat16_t",
        template_defs: Mapping[str, str] | None = None,
        buf_overrides: Mapping[str, str] | None = None,
        min_gpu_generation: str | None = None,
        requires_metal4: bool = False,
        check_const_device: bool = True,
        precision_contract: str | Sequence[str] | None = None,
    ) -> None:
        hp_str, hp_flag = self._normalize_hot_path(hot_path, is_hot_path)
        key = f"{self.module}::{label}"
        self._append_spec(
            KernelAuditSpec(
                key=key,
                package=self.package,
                module=self.module,
                label=label,
                header=str(rec.get("header", "")),
                source=str(rec.get("source", "")),
                input_names=tuple(rec.get("input_names", ())),
                output_names=tuple(rec.get("output_names", ())),
                t_metal=t_metal,
                template_defs=dict(template_defs or {}),
                buf_overrides=dict(buf_overrides or {}),
                atomic_outputs=bool(rec.get("atomic_outputs", False)),
                math_mode=str(rec.get("math_mode", "fast")),
                min_gpu_generation=min_gpu_generation,
                requires_metal4=requires_metal4,
                check_const_device=check_const_device,
                hot_path=hp_str,
                is_hot_path=hp_flag,
                precision_contract=normalize_precision_contract(precision_contract),
            )
        )

    def capture_one(
        self,
        label: str,
        mod: Any,
        fn_call: Callable[[], Any],
        *,
        hot_path: str | bool = "",
        is_hot_path: bool | None = None,
        t_metal: str = "bfloat16_t",
        template_defs: Mapping[str, str] | None = None,
        buf_overrides: Mapping[str, str] | None = None,
        min_gpu_generation: str | None = None,
        requires_metal4: bool = False,
        check_const_device: bool = True,
        stop_after: int | None = None,
        pick_index: int = -1,
        expected_name: str | None = None,
        precision_contract: str | Sequence[str] | None = None,
    ) -> None:
        hp_str, hp_flag = self._normalize_hot_path(hot_path, is_hot_path)
        norm_contract = normalize_precision_contract(precision_contract)
        saved = _snapshot_and_clear_module_caches(mod)
        try:
            recs = _capture_kernels(fn_call, stop_after=stop_after)
            if not recs:
                raise RuntimeError("Builder returned without invoking mx.fast.metal_kernel")
            if expected_name is not None:
                matched = [r for r in recs if str(r.get("name", "")) == expected_name]
                if not matched:
                    got_names = [str(r.get("name", "")) for r in recs]
                    raise RuntimeError(
                        f"Expected metal_kernel name {expected_name!r}, captured {got_names!r}"
                    )
                chosen = matched[pick_index]
            else:
                chosen = recs[pick_index]
            self.add_captured(
                label,
                chosen,
                hot_path=hp_str,
                is_hot_path=hp_flag,
                t_metal=t_metal,
                template_defs=template_defs,
                buf_overrides=buf_overrides,
                min_gpu_generation=min_gpu_generation,
                requires_metal4=requires_metal4,
                check_const_device=check_const_device,
                precision_contract=norm_contract,
            )
        except Exception as exc:
            self._append_spec(
                KernelAuditSpec(
                    key=f"{self.module}::{label}",
                    package=self.package,
                    module=self.module,
                    label=label,
                    hot_path=hp_str,
                    is_hot_path=hp_flag,
                    capture_error=f"capture error: {exc}",
                    precision_contract=norm_contract,
                )
            )
        finally:
            _restore_and_scrub_module(mod, saved)

    def capture_many(
        self,
        mod: Any,
        fn_call: Callable[[], Any],
        *,
        prefix: str = "",
        hot_path: str | bool = "",
        is_hot_path: bool | None = None,
        t_metal: str = "bfloat16_t",
        template_defs: Mapping[str, str] | None = None,
        buf_overrides: Mapping[str, str] | None = None,
        min_gpu_generation: str | None = None,
        requires_metal4: bool = False,
        check_const_device: bool = True,
        stop_after: int | None = None,
        per_name_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        precision_contract: str | Sequence[str] | None = None,
    ) -> None:
        hp_str, hp_flag = self._normalize_hot_path(hot_path, is_hot_path)
        norm_contract = normalize_precision_contract(precision_contract)
        saved = _snapshot_and_clear_module_caches(mod)
        try:
            recs = _capture_kernels(fn_call, stop_after=stop_after)
            if not recs:
                raise RuntimeError("Builder returned without invoking mx.fast.metal_kernel")
            seen: dict[str, int] = {}
            for rec in recs:
                raw_name = str(rec["name"])
                cnt = seen.get(raw_name, 0)
                seen[raw_name] = cnt + 1
                lbl = f"{prefix}{raw_name}" if cnt == 0 else f"{prefix}{raw_name}_{cnt}"
                extra = dict((per_name_overrides or {}).get(raw_name, {}))
                eff_ov = dict(buf_overrides or {})
                eff_ov.update(extra.get("buf_overrides", {}))
                eff_td = dict(template_defs or {})
                eff_td.update(extra.get("template_defs", {}))
                self.add_captured(
                    lbl,
                    rec,
                    hot_path=extra.get("hot_path", hp_str),
                    is_hot_path=extra.get("is_hot_path", hp_flag),
                    t_metal=str(extra.get("t_metal", t_metal)),
                    template_defs=eff_td,
                    buf_overrides=eff_ov,
                    min_gpu_generation=extra.get("min_gpu_generation", min_gpu_generation),
                    requires_metal4=bool(extra.get("requires_metal4", requires_metal4)),
                    check_const_device=bool(extra.get("check_const_device", check_const_device)),
                    precision_contract=extra.get("precision_contract", norm_contract),
                )
        except Exception as exc:
            self._append_spec(
                KernelAuditSpec(
                    key=f"{self.module}::{prefix}capture",
                    package=self.package,
                    module=self.module,
                    label=f"{prefix}capture",
                    hot_path=hp_str,
                    is_hot_path=hp_flag,
                    capture_error=f"capture error: {exc}",
                    precision_contract=norm_contract,
                )
            )
        finally:
            _restore_and_scrub_module(mod, saved)


# ---------------------------------------------------------------------------
# Registered Module Collectors (ALL 35 Metal Kernel Modules on main)
# ---------------------------------------------------------------------------

def _collect_fast_shared_l5_metal(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import l5_metal as lm

    for block_size in (64, 4096):
        ctx.capture_one(
            f"rht{block_size}_bf16",
            lm,
            lambda bs=block_size: lm._get_rht_kernel(bs, mx.bfloat16, mx.bfloat16, False),
            hot_path="L5 FWHT activation transform",
            t_metal="bfloat16_t",
            buf_overrides={
                "x_in": "const device bfloat16_t*",
                "sign_bits": "const device uint*",
                "params": "const device uint*",
                "x_out": "device bfloat16_t*",
            },
        )
    for bt in (2, 4):
        for r, rn in ((3, 2), (4, 2), (5, 1)):
            for dg in ((False, True) if r >= 4 else (False,)):
                for dt, tname in (("bf16", "bfloat16_t"), ("fp16", "half")):
                    ctx.capture_one(
                        f"l5_sparse_grp_bt{bt}_r{r}_dg{int(dg)}_{dt}",
                        lm,
                        lambda bt=bt, r=r, rn=rn, dg=dg: lm._get_l5_sparse_grouped_kernel(
                            bt, r, 8, rn, True, True, True, dg
                        ),
                        hot_path="L5 MoE sparse grouped",
                        t_metal=tname,
                    )
    # fs-0gto: reachable non-kl8 L5 sparse grouped k_lanes from DRY select_k_lanes
    for r, rn, dg, kls in (
        (3, 4, False, (2, 4, 8, 16)),
        (4, 2, True, (2, 4, 16, 32)),
        (5, 1, True, (2, 4, 16, 32)),
    ):
        for kl in kls:
            ctx.capture_one(
                f"l5_sparse_grp_bt4_r{r}_kl{kl}_rn{rn}_dg{int(dg)}_bf16",
                lm,
                lambda r=r, rn=rn, dg=dg, kl=kl: lm._get_l5_sparse_grouped_kernel(
                    4, r, kl, rn, True, True, True, dg
                ),
                hot_path=f"L5 MoE sparse grouped kl={kl} (fs-0gto)",
                t_metal="bfloat16_t",
            )
    for bt in (2, 4):
        for r in (4, 5):
            ctx.capture_one(
                f"l5_sparse_grp_lut_bt{bt}_r{r}_dg1_bf16",
                lm,
                lambda bt=bt, r=r: lm._get_l5_sparse_grouped_lut_kernel(bt, r, True, True, True),
                hot_path="L5 MoE sparse grouped integer-LUT (fs-82ev)",
                t_metal="bfloat16_t",
            )
            ctx.capture_one(
                f"l5_sparse_grp_lut_bt{bt}_r{r}_dg1_scat_bf16",
                lm,
                lambda bt=bt, r=r: lm._get_l5_sparse_grouped_lut_kernel(
                    bt, r, True, True, True, dual_grid=True, use_out_scatter=True
                ),
                hot_path="L5 MoE sparse grouped integer-LUT epilogue scatter (fs-l55r)",
                t_metal="bfloat16_t",
            )
    ctx.capture_one(
        "l5_sparse_grp_reg_bt4_r4_dg1_scat_f32",
        lm,
        lambda: lm._get_l5_sparse_grouped_kernel(
            4, 4, 8, 2, True, True, True, dual_grid=True, use_out_scatter=True
        ),
        hot_path="L5 MoE sparse grouped reg FP32 epilogue scatter (fs-l55r)",
        t_metal="float",
    )
    for r, kl, rn, dt, tname in (
        (3, 8, 2, "bf16", "bfloat16_t"),
        (3, 2, 4, "bf16", "bfloat16_t"),
        (3, 4, 4, "bf16", "bfloat16_t"),
        (3, 8, 4, "bf16", "bfloat16_t"),
        (3, 16, 4, "bf16", "bfloat16_t"),
        (4, 2, 2, "bf16", "bfloat16_t"),
        (4, 4, 2, "bf16", "bfloat16_t"),
        (4, 8, 2, "fp16", "half"),
        (4, 8, 2, "bf16", "bfloat16_t"),
        (4, 16, 2, "bf16", "bfloat16_t"),
        (4, 32, 2, "bf16", "bfloat16_t"),
        (5, 2, 1, "bf16", "bfloat16_t"),
        (5, 4, 1, "bf16", "bfloat16_t"),
        (5, 8, 1, "fp16", "half"),
        (5, 8, 1, "bf16", "bfloat16_t"),
        (5, 16, 1, "bf16", "bfloat16_t"),
        (5, 32, 1, "bf16", "bfloat16_t"),
    ):
        ctx.capture_one(
            f"l5_bsep_r{r}_kl{kl}_rn{rn}_{dt}",
            lm,
            lambda r=r, kl=kl, rn=rn: lm._get_l5_b_sep_kernel(
                box_bits=r, k_lanes=kl, rn=rn, tg_simds=4, symmetric=True, use_subgain=True, dual_grid=(r >= 4)
            ),
            hot_path="L5 M=1 B_sep decode",
            t_metal=tname,
        )
    for r in (4, 5):
        ctx.capture_one(
            f"l5_bsep_lut_r{r}_dg1_bf16",
            lm,
            lambda r=r: lm._get_l5_b_sep_lut_kernel(
                box_bits=r, symmetric=True, use_subgain=True, dual_grid=True
            ),
            hot_path="L5 M=1 R4/R5 BF16 LUT decode (fs-twyp)",
            t_metal="bfloat16_t",
        )
    for bm in (2, 3, 4):
        for r in (4, 5):
            ctx.capture_one(
                f"l5_mt_lut_bm{bm}_r{r}_bf16",
                lm,
                lambda bm=bm, r=r: lm._get_l5_b_sep_mt_lut_kernel(
                    bm=bm, box_bits=r, symmetric=True, use_subgain=True, dual_grid=True
                ),
                hot_path="L5 M=2..4 R4/R5 BF16 MT-LUT (fs-3gia)",
                t_metal="bfloat16_t",
            )
    for bm, r, rn in ((2, 4, 2), (4, 4, 2), (4, 5, 1), (4, 5, 2), (8, 4, 2), (8, 5, 1), (8, 5, 2)):
        ctx.capture_one(
            f"l5_bsep_mt_bm{bm}_r{r}_rn{rn}_dg1_bf16",
            lm,
            lambda bm=bm, r=r, rn=rn: lm._get_l5_b_sep_mt_kernel(
                bm=bm, box_bits=r, k_lanes=8, rn=rn, tg_simds=4, symmetric=True, use_subgain=True, dual_grid=True
            ),
            hot_path="L5 M=2..8 B_sep multi-token decode (fs-gzap)",
            t_metal="bfloat16_t",
        )
    for kl in (2, 4, 16, 32):
        ctx.capture_one(
            f"l5_bsep_mt_bm2_r4_kl{kl}_rn2_dg1_bf16",
            lm,
            lambda kl=kl: lm._get_l5_b_sep_mt_kernel(
                bm=2, box_bits=4, k_lanes=kl, rn=2, tg_simds=4, symmetric=True, use_subgain=True, dual_grid=True
            ),
            hot_path=f"L5 M=2 B_sep multi-token decode kl={kl} (fs-0gto)",
            t_metal="bfloat16_t",
        )
    for mk in ("dense", "grouped"):
        for bm in (16, 32):
            for r in (4, 5):
                ctx.capture_one(
                    f"l5_mma_{mk}_bm{bm}_r{r}_dg1_bf16",
                    lm,
                    lambda mk=mk, bm=bm, r=r: lm._get_l5_mma_kernel(
                        mk, bm, 64, r, True, True, mx.bfloat16, mk == "grouped", True
                    ),
                    hot_path="L5 Prefill / B>=5 MMA",
                    t_metal="bfloat16_t",
                )
    for bm in (16, 32):
        for r in (4, 5):
            ctx.capture_one(
                f"l5_mma_grouped_bm{bm}_r{r}_dg1_scat_bf16",
                lm,
                lambda bm=bm, r=r: lm._get_l5_mma_kernel(
                    "grouped", bm, 64, r, True, True, mx.bfloat16, True, dual_grid=True, use_out_scatter=True
                ),
                hot_path="L5 MoE MMA grouped epilogue scatter (fs-l55r)",
                t_metal="bfloat16_t",
            )
    for em in ("fast", "accurate"):
        for r in (4, 5):
            ctx.capture_one(
                f"l5_enc_{em}_r{r}_dg1",
                lm,
                lambda em=em, r=r: lm._get_l5_fused_enc_kernel(
                    encoder_mode=em, box_bits=r, apply_fwht64=True, use_subgain=True, dual_grid=True
                ),
                hot_path="L5 GPU weight packager (offline)",
                is_hot_path=False,
                t_metal="float",
                buf_overrides={
                    "w": "const device float*",
                    "alpha_grid": "const device float*",
                    "out_fused": "device uint*",
                    "fused": "device uint*",
                },
            )
    # Apple10 NAX kernels (skipped cleanly on Apple9 hosts)
    ctx.capture_one(
        "l5_nax_mpp_dense_bm64_r4_bf16",
        lm,
        lambda: lm._get_l5_nax_mpp_kernel(
            bm=64, bn=64, num_sgs=4, box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, dual_grid=True
        ),
        hot_path="L5 Apple10 NAX MPP dense",
        t_metal="bfloat16_t",
        min_gpu_generation="apple10",
        requires_metal4=True,
    )
    ctx.capture_one(
        "l5_naxtile_dense_bm64_r4_bf16",
        lm,
        lambda: lm._get_l5_naxtile_kernel(
            mode_kind="dense", bm=64, bn=64, wm=2, wn=2, sk=16, box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, dual_grid=True
        ),
        hot_path="L5 Apple10 NAXTile dense",
        t_metal="bfloat16_t",
        min_gpu_generation="apple10",
        requires_metal4=True,
    )
    for bm, wm in ((16, 1), (32, 2), (64, 2)):
        ctx.capture_one(
            f"l5_naxtile_grp_bm{bm}_r4_dg1_scat_bf16",
            lm,
            lambda bm=bm, wm=wm: lm._get_l5_naxtile_kernel(
                mode_kind="grouped",
                bm=bm,
                bn=64,
                wm=wm,
                wn=2,
                sk=32,
                box_bits=4,
                symmetric=True,
                use_subgain=True,
                dtype=mx.bfloat16,
                use_explicit_lhs=True,
                dual_grid=True,
                use_out_scatter=True,
            ),
            hot_path="L5 Apple10 NAXTile grouped epilogue scatter (fs-l55r)",
            t_metal="bfloat16_t",
            min_gpu_generation="apple10",
            requires_metal4=True,
        )


def _collect_fast_shared_l5_d8(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import l5_d8 as d8

    for bpw in (3, 4):
        ctx.capture_one(
            f"l5_d8_{bpw}bpw_lut_qmv_bf16",
            d8,
            lambda bpw=bpw: d8._get_l5_d8_lut_qmv_kernel(bpw, multi_row=False),
            hot_path="L5-D8 M=1 LUT QMV (fs-9jse)",
            t_metal="bfloat16_t",
        )
        ctx.capture_one(
            f"l5_d8_{bpw}bpw_exact_f32_qmv",
            d8,
            lambda bpw=bpw: d8._get_l5_d8_f32_qmv_kernel(bpw),
            hot_path="L5-D8 exact FP32 QMV",
            t_metal="float",
        )
        for bm in (16, 32):
            ctx.capture_one(
                f"l5_d8_{bpw}bpw_mma_bm{bm}_bf16",
                d8,
                lambda bpw=bpw, bm=bm: d8._get_l5_d8_mma_kernel(bpw, bm, mx.bfloat16),
                hot_path="L5-D8 M>=2 tiled MMA",
                t_metal="bfloat16_t",
            )
        ctx.capture_one(
            f"l5_d8_{bpw}bpw_mt_lut_bm4_bf16",
            d8,
            lambda bpw=bpw: d8._get_l5_d8_mt_lut_kernel(bpw, 4),
            hot_path="L5-D8 M=2..4 MT-LUT",
            t_metal="bfloat16_t",
        )
        ctx.capture_one(
            f"l5_d8_{bpw}bpw_naxtile_bm64_bf16",
            d8,
            lambda bpw=bpw: d8._get_l5_d8_naxtile_kernel(
                bpw=bpw, bm=64, bn=64, wm=2, wn=2, sk=16, dtype=mx.bfloat16
            ),
            hot_path="L5-D8 Apple10 NAXTile",
            t_metal="bfloat16_t",
            min_gpu_generation="apple10",
            requires_metal4=True,
        )
        ctx.capture_one(
            f"l5_d8_enc_{bpw}bpw_fast_fwht128",
            d8,
            lambda bpw=bpw: d8._get_l5_d8_enc_kernel(
                bpw=bpw, encoder_mode="fast", fwht_mode="fwht128", enable_coarse_bit=False
            ),
            hot_path="L5-D8 offline GPU encoder (fwht128)",
            is_hot_path=False,
            t_metal="float",
            buf_overrides={
                "w_in": "const device float*",
                "sched": "const device float*",
                "params": "const device uint*",
                "out_fused": "device uint*",
                "stats": "device float*",
            },
        )
        ctx.capture_one(
            f"l5_d8_enc_{bpw}bpw_fast_fwht64_c1",
            d8,
            lambda bpw=bpw: d8._get_l5_d8_enc_kernel(
                bpw=bpw, encoder_mode="fast", fwht_mode="fwht64", enable_coarse_bit=True
            ),
            hot_path="L5-D8 offline GPU encoder (fwht64 coarse)",
            is_hot_path=False,
            t_metal="float",
            buf_overrides={
                "w_in": "const device float*",
                "sched": "const device float*",
                "params": "const device uint*",
                "out_fused": "device uint*",
                "stats": "device float*",
            },
        )
        ctx.capture_one(
            f"l5_d8_enc_{bpw}bpw_fast_none_hdiag",
            d8,
            lambda bpw=bpw: d8._get_l5_d8_enc_kernel(
                bpw=bpw,
                encoder_mode="fast",
                fwht_mode="none",
                enable_coarse_bit=True,
                use_h_diag=True,
            ),
            hot_path="L5-D8 offline GPU encoder (h_diag weighted)",
            is_hot_path=False,
            t_metal="float",
            buf_overrides={
                "w_in": "const device float*",
                "h_diag": "const device float*",
                "sched": "const device float*",
                "params": "const device uint*",
                "out_fused": "device uint*",
                "stats": "device float*",
            },
        )


def _collect_fast_shared_e8_lattice(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import e8_lattice as e8

    e8_ov = {
        "codes": "const device uint*",
        "scales": "const device half*",
        "cl_fused": "const device uint*",
    }
    ctx.capture_one(
        "e8_fwht64_bf16",
        e8,
        lambda: e8._get_fwht64_kernel(mx.bfloat16, mx.bfloat16),
        hot_path="E8 FWHT-64 transform",
        t_metal="bfloat16_t",
        buf_overrides={"x": "const device bfloat16_t*", "signs": "const device int8_t*", "out": "device bfloat16_t*"},
    )
    ctx.capture_one(
        "e8_enc_3b_g64",
        e8,
        lambda: e8._get_e8_enc_kernel(),
        hot_path="E8 GPU 3-bit quantizer",
        t_metal="float",
        buf_overrides={"w": "const device float*", "codes": "device uint*", "scales": "device half*"},
    )
    ctx.capture_one(
        "e8_tile_builder_cap256",
        e8,
        lambda: e8._get_tile_builder_kernel(256),
        hot_path="E8 MoE sorted tile builder",
        t_metal="uint",
    )
    ctx.capture_one(
        "e8_tile_builder_count_mt",
        e8,
        lambda: e8._get_tile_builder_count_mt_kernel(),
        hot_path="E8 MoE multi-TG sorted tile builder Pass 1 (fs-l55r)",
        t_metal="uint",
    )
    ctx.capture_one(
        "e8_tile_builder_emit_mt",
        e8,
        lambda: e8._get_tile_builder_emit_mt_kernel(),
        hot_path="E8 MoE multi-TG sorted tile builder Pass 2 (fs-l55r)",
        t_metal="uint",
    )
    ctx.capture_one(
        "e8_swiglu_fwht64_bf16",
        e8,
        lambda: e8._get_swiglu_fwht64_kernel(mx.bfloat16, mx.bfloat16, False),
        hot_path="E8 fused SwiGLU + FWHT-64",
        t_metal="bfloat16_t",
        buf_overrides={"gate": "const device bfloat16_t*", "up": "const device bfloat16_t*", "signs": "const device int8_t*", "out": "device bfloat16_t*"},
        precision_contract=_ACT_SAFE_CONTRACTS,
    )
    for bits in (2, 3):
        for kl in (8, 16):
            for cm in (("none", "wc1_c") if bits == 2 else ("none",)):
                ctx.capture_one(
                    f"e8_{bits}b_dec_kl{kl}_{cm}_bf16",
                    e8,
                    lambda bits=bits, kl=kl, cm=cm: e8._get_e8_decode_kernel(bits, kl, True, cm),
                    hot_path="E8 M=1 QMV decode",
                    t_metal="bfloat16_t",
                    buf_overrides=e8_ov,
                )
    for kl in (8, 16):
        for cm in ("none", "wc1_c"):
            ctx.capture_one(
                f"e8_2b_cl1152_kl{kl}_{cm}_bf16",
                e8,
                lambda kl=kl, cm=cm: e8._get_e8_2b_cl1152_kernel(kl, True, cm),
                hot_path="E8-2b cl1152 decode",
                t_metal="bfloat16_t",
                buf_overrides=e8_ov,
            )
    for bt in (2, 4):
        for bits, cl in ((3, False), (2, False), (2, True)):
            ctx.capture_one(
                f"e8_sparse_grp_bt{bt}_{bits}b_cl{int(cl)}_bf16",
                e8,
                lambda bt=bt, bits=bits, cl=cl: e8._get_sparse_grouped_kernel(
                    bt, bits, 8, True, True, cl1152=cl, compand_mode="wc1_c" if (bits == 2 and cl) else "none"
                ),
                hot_path="E8 MoE sparse grouped (fs-n7gy)",
                t_metal="bfloat16_t",
                buf_overrides=e8_ov,
            )
    for bt in (2, 4):
        ctx.capture_one(
            f"e8_dense_reg_bt{bt}_3b_bf16",
            e8,
            lambda bt=bt: e8._get_sparse_grouped_kernel(bt, 3, 16, True, False, mode_kind="dense"),
            hot_path="E8 dense Apple9 reg bypass (fs-l55r)",
            t_metal="bfloat16_t",
            buf_overrides=e8_ov,
        )
    for bits, cl in ((3, False), (2, True)):
        ctx.capture_one(
            f"e8_sparse_grp_bt4_{bits}b_cl{int(cl)}_scat_bf16",
            e8,
            lambda bits=bits, cl=cl: e8._get_sparse_grouped_kernel(
                4,
                bits,
                8,
                True,
                True,
                cl1152=cl,
                compand_mode="wc1_c" if (bits == 2 and cl) else "none",
                use_out_scatter=True,
            ),
            hot_path="E8 MoE sparse grouped epilogue scatter (fs-l55r)",
            t_metal="bfloat16_t",
            buf_overrides=e8_ov,
        )
    for bm in (16, 32):
        ctx.capture_one(
            f"e8_dense_mma_bm{bm}_3b_bf16",
            e8,
            lambda bm=bm: e8._get_mma_grouped_kernel(bm, 64, 3, True, mx.bfloat16, False, mode_kind="dense"),
            hot_path="E8 dense Apple9 MMA bypass (fs-l55r)",
            t_metal="bfloat16_t",
            buf_overrides=e8_ov,
        )
        for bits, cl in ((3, False), (2, True)):
            ctx.capture_one(
                f"e8_mma_grp_bm{bm}_{bits}b_cl{int(cl)}_bf16",
                e8,
                lambda bm=bm, bits=bits, cl=cl: e8._get_mma_grouped_kernel(
                    bm, 64, bits, True, mx.bfloat16, True, cl1152=cl
                ),
                hot_path="E8 MoE MMA prefill",
                t_metal="bfloat16_t",
                buf_overrides=e8_ov,
            )
            ctx.capture_one(
                f"e8_mma_grp_bm{bm}_{bits}b_cl{int(cl)}_scat_bf16",
                e8,
                lambda bm=bm, bits=bits, cl=cl: e8._get_mma_grouped_kernel(
                    bm, 64, bits, True, mx.bfloat16, True, cl1152=cl, use_out_scatter=True
                ),
                hot_path="E8 MoE MMA grouped epilogue scatter (fs-l55r)",
                t_metal="bfloat16_t",
                buf_overrides=e8_ov,
            )
    # Apple10 NAX kernels
    ctx.capture_one(
        "e8_nax_mpp_bm64_3b_bf16",
        e8,
        lambda: e8._get_e8_nax_mpp_kernel(bm=64, bn=64, num_sgs=4, bits=3, symmetric=True, dtype=mx.bfloat16),
        hot_path="E8 Apple10 NAX MPP",
        t_metal="bfloat16_t",
        buf_overrides=e8_ov,
        min_gpu_generation="apple10",
        requires_metal4=True,
    )
    ctx.capture_one(
        "e8_naxtile_bm64_3b_bf16",
        e8,
        lambda: e8._get_e8_naxtile_kernel(mode_kind="dense", bm=64, bn=64, wm=2, wn=2, sk=16, bits=3, symmetric=True, dtype=mx.bfloat16),
        hot_path="E8 Apple10 NAXTile",
        t_metal="bfloat16_t",
        buf_overrides=e8_ov,
        min_gpu_generation="apple10",
        requires_metal4=True,
    )
    for bm, wm in ((16, 1), (32, 2), (64, 2)):
        ctx.capture_one(
            f"e8_naxtile_grp_bm{bm}_3b_scat_bf16",
            e8,
            lambda bm=bm, wm=wm: e8._get_e8_naxtile_kernel(
                mode_kind="grouped",
                bm=bm,
                bn=64,
                wm=wm,
                wn=2,
                sk=32,
                bits=3,
                symmetric=True,
                dtype=mx.bfloat16,
                use_explicit_lhs=True,
                use_out_scatter=True,
            ),
            hot_path="E8 Apple10 NAXTile grouped epilogue scatter (fs-l55r)",
            t_metal="bfloat16_t",
            buf_overrides=e8_ov,
            min_gpu_generation="apple10",
            requires_metal4=True,
        )


def _collect_fast_shared_kv_decode_metal(ctx: _CollectorCtx) -> None:
    from fast_shared import _kv_decode_metal as kvd

    kv_ov = {
        "Q": "const device bfloat16_t*",
        "Kw": "const device uint*",
        "Vw": "const device uint*",
        "Ks": "const device bfloat16_t*",
        "Kb": "const device bfloat16_t*",
        "Vs": "const device bfloat16_t*",
        "Vb": "const device bfloat16_t*",
        "params": "const device int*",
        "fparams": "const device float*",
        "Ksink": "const device bfloat16_t*",
        "Vsink": "const device bfloat16_t*",
        "Khot": "const device bfloat16_t*",
        "Vhot": "const device bfloat16_t*",
        "RStarts": "const device int*",
        "REnds": "const device int*",
        "RHotLens": "const device int*",
        "o_out": "device float*",
        "m_out": "device float*",
        "l_out": "device float*",
        "out": "device bfloat16_t*",
        "lse_out": "device float*",
    }
    has_resolver = hasattr(kvd, "_resolve_sg_and_block")
    for kb, vb, gt, sh in (
        (4, 4, 4, False),
        (4, 4, 4, True),
        (8, 8, 4, True),
        (4, 3, 4, True),
        (4, 4, 2, True),
        (8, 8, 2, True),
    ):
        if has_resolver:
            sg_q, sg_t, bt = kvd._resolve_sg_and_block(head_dim=256, gqa_tile=gt, s_len=1, num_sg=None, block_t=None)
        else:
            sg_q, sg_t, bt = (1, 4, 32) if gt >= 3 else (1, 8, 16)
        ctx.capture_one(
            f"kv_dec_d256_k{kb}v{vb}_gt{gt}_sh{int(sh)}",
            kvd,
            lambda kb=kb, vb=vb, gt=gt, sg_q=sg_q, sg_t=sg_t, bt=bt, sh=sh: kvd._build_flash_decode_d256_kernel(
                kb, vb, gt, sg_q, sg_t, bt, sh, False, False, False
            ),
            hot_path="Dense FlashDecoding D=256",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=kv_ov,
        )
    for kb, vb, gt, sh in ((4, 4, 4, True), (8, 8, 4, True), (4, 3, 4, True), (4, 4, 2, True)):
        if has_resolver:
            sg_q, sg_t, _bt = kvd._resolve_sg_and_block(head_dim=128, gqa_tile=gt, s_len=1, num_sg=None, block_t=None)
            fn_d128 = lambda kb=kb, vb=vb, gt=gt, sg_q=sg_q, sg_t=sg_t, sh=sh: kvd._build_flash_decode_d128_2tok_kernel(
                kb, vb, gt, sg_q, sg_t, sh, False, False, False
            )
        else:
            sg_q, sg_t = (1, 4) if gt >= 3 else (1, 8)
            fn_d128 = lambda kb=kb, vb=vb, gt=gt, sg_q=sg_q, sg_t=sg_t, sh=sh: kvd._build_flash_decode_d128_2tok_kernel(
                kb, vb, gt, sg_q, sg_t, sh, False, False, False
            )
        ctx.capture_one(
            f"kv_dec_d128_k{kb}v{vb}_gt{gt}_sh{int(sh)}",
            kvd,
            fn_d128,
            hot_path="Dense FlashDecoding D=128",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=kv_ov,
        )
    for d in (128, 256):
        for sp in (8, 32):
            ctx.capture_one(
                f"kv_dec_reduce_d{d}_sp{sp}",
                kvd,
                lambda d=d, sp=sp: kvd._build_splitk_reduce_exp2_kernel(d, sp, False),
                hot_path="FlashDecoding Stage-2 Split-K reduce",
                t_metal="bfloat16_t",
                template_defs={"T": "bfloat16_t"},
                buf_overrides=kv_ov,
            )


def _collect_fast_shared_gdn_kernels(ctx: _CollectorCtx) -> None:
    from fast_shared import gdn_kernels as gdn

    gdn_tdefs = {
        "InT": "bfloat16_t",
        "StT": "float",
        "Hv": "32",
        "Hk": "16",
        "Dk": "128",
        "Dv": "128",
        "TILE_ROWS": "4",
        "TG_DV": "16",
    }
    gdn_ov = {
        "q": "const device bfloat16_t*",
        "k": "const device bfloat16_t*",
        "v": "const device bfloat16_t*",
        "g": "const device float*",
        "beta": "const device float*",
        "state_in": "const device float*",
        "state_out": "device float*",
        "state_codes_in": "const device int8_t*",
        "state_codes_out": "device int8_t*",
        "state_scales_in": "const device bfloat16_t*",
        "state_scales_out": "device bfloat16_t*",
        "state_ef_in": "const device ushort*",
        "state_ef_out": "device ushort*",
        "state_pool": "const device float*",
        "state_codes_pool": "const device int8_t*",
        "state_scales_pool": "const device bfloat16_t*",
        "state_ef_pool": "const device ushort*",
        "y": "device bfloat16_t*",
        "out_y": "device bfloat16_t*",
        "dims": "const device int*",
        "flags": "const device uchar*",
        "slot_ids": "const device int*",
        "slot_idx": "const device int*",
        "t_arr": "const device int*",
        "v_lens": "const device int*",
        "mask": "const device uchar*",
        "x": "const device bfloat16_t*",
        "conv_w": "const device bfloat16_t*",
        "a_in": "const device bfloat16_t*",
        "b_in": "const device bfloat16_t*",
        "a_log": "const device float*",
        "dt_bias": "const device float*",
        "q_out": "device bfloat16_t*",
        "k_out": "device bfloat16_t*",
        "v_out": "device bfloat16_t*",
        "g_out": "device float*",
        "beta_out": "device bfloat16_t*",
        "parent_idx": "const device int*",
        "tree_depth": "const device int*",
        "state_slots": "device float*",
        "conv_slots": "device bfloat16_t*",
        "out_Ab": "device float*",
        "out_QK_g": "device float*",
        "out_head": "device float*",
        "out_tail": "device float*",
        "out_chunk_decay": "device float*",
        "in_Ab": "const device float*",
        "in_QK_g": "const device float*",
        "in_head": "const device float*",
        "in_tail": "const device float*",
        "in_chunk_decay": "const device float*",
        "ring_k": "const device bfloat16_t*",
        "ring_v": "const device bfloat16_t*",
        "ring_g": "const device float*",
        "ring_beta": "const device float*",
        "cu_seqlens": "const device int*",
        "tok_row": "const device int*",
        "tok_off": "const device int*",
    }
    for st in ("dense", "i8", "i8_ef4"):
        for eo in ((False, True) if st == "dense" else (False,)):
            ctx.capture_one(
                f"gdn_dec_shared_{st}_eo{int(eo)}",
                gdn,
                lambda st=st, eo=eo: gdn._make_gdn_decode_shared_kernel(
                    segmented=False, state=st, exact_order=eo
                ),
                hot_path="GDN B=1/batched decode",
                t_metal="bfloat16_t",
                template_defs=gdn_tdefs,
                buf_overrides=gdn_ov,
            )
    for st in ("dense", "i8_ef4"):
        ctx.capture_one(
            f"gdn_slot_{st}",
            gdn,
            lambda st=st: gdn._get_gdn_slot_kernel(state=st, masked=False, exact_order=False),
            hot_path="GDN rolling slot decode",
            t_metal="bfloat16_t",
            template_defs=gdn_tdefs,
            buf_overrides=gdn_ov,
        )
        ctx.capture_one(
            f"gdn_slot_{st}_varlen",
            gdn,
            lambda st=st: gdn._get_gdn_slot_kernel(
                state=st, masked=False, exact_order=False, varlen=True
            ),
            hot_path="GDN rolling varlen FF coalesced decode",
            t_metal="bfloat16_t",
            template_defs=gdn_tdefs,
            buf_overrides=gdn_ov,
        )
    ctx.capture_one(
        "gdn_fused_pre",
        gdn,
        lambda: gdn._get_fused_gdn_pre_kernel(),
        hot_path="GDN fused conv+qknorm+gates",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "HEAD_DIM": "128", "BF16_EXACT": "true"},
        buf_overrides=gdn_ov,
    )
    ctx.capture_one(
        "gdn_fused_pre_varlen",
        gdn,
        lambda: gdn._get_fused_gdn_pre_varlen_kernel(),
        hot_path="GDN fused varlen conv+qknorm+gates",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "HEAD_DIM": "128", "BF16_EXACT": "true"},
        buf_overrides=gdn_ov,
    )
    ctx.capture_one(
        "gdn_tree_wy_prep",
        gdn,
        lambda: gdn._get_gdn_tree_wy_prep_kernel(has_ring=False),
        hot_path="GDN speculative tree WY prep",
        t_metal="bfloat16_t",
        template_defs={**gdn_tdefs, "MAX_N": "16"},
        buf_overrides={
            **gdn_ov,
            "parent_ids": "const device int*",
            "N_arr": "const device int*",
        },
    )
    ctx.capture_one(
        "gdn_tree_wy_verify_dense",
        gdn,
        lambda: gdn._get_gdn_tree_wy_verify_kernel(state="dense", has_state=True, has_ring=False),
        hot_path="GDN speculative tree WY verify",
        t_metal="bfloat16_t",
        template_defs={**gdn_tdefs, "MAX_N": "16"},
        buf_overrides={
            **gdn_ov,
            "parent_ids": "const device int*",
            "N_arr": "const device int*",
            "v_tilde": "device float*",
        },
    )
    ctx.capture_one(
        "gdn_tree_wy_verify_small8_dense",
        gdn,
        lambda: gdn._get_gdn_tree_wy_verify_small8_kernel(state="dense", has_state=True),
        hot_path="GDN speculative tree WY verify N<=8 small8",
        t_metal="bfloat16_t",
        template_defs={**gdn_tdefs, "MAX_N": "8"},
        buf_overrides={
            **gdn_ov,
            "parent_ids": "const device int*",
            "N_arr": "const device int*",
            "v_tilde": "device float*",
        },
    )
    ctx.capture_one(
        "gdn_replay_flush_i8_ef4",
        gdn,
        lambda: gdn._get_gdn_replay_flush_kernel(state="i8_ef4", has_state=True),
        hot_path="GDN ReplaySSM flush",
        t_metal="bfloat16_t",
        template_defs={**gdn_tdefs, "TILE_R": "16"},
        buf_overrides={
            **gdn_ov,
            "k_ring": "const device bfloat16_t*",
            "v_tilde_ring": "const device float*",
            "log_g_ring": "const device float*",
            "l_arr": "const device int*",
        },
    )
    ctx.capture_one(
        "gdn_chunk_wy_prep_c32",
        gdn,
        lambda: gdn._get_gdn_chunk_wy_prep_kernel(),
        hot_path="GDN Chunkwise WY prefill prep (fs-3b5m)",
        t_metal="bfloat16_t",
        template_defs={"InT": "bfloat16_t", "Hv": "32", "Hk": "16", "Dk": "128"},
        buf_overrides=gdn_ov,
    )
    for has_state in (False, True):
        for dk in (64, 128):
            ctx.capture_one(
                f"gdn_chunk_wy_scan_d{dk}_s{int(has_state)}",
                gdn,
                lambda has_state=has_state, dk=dk: gdn._get_gdn_chunk_wy_scan_kernel(
                    has_state=has_state, dk=dk
                ),
                hot_path="GDN Chunkwise WY prefill scan (fs-3b5m)",
                t_metal="bfloat16_t",
                template_defs={"InT": "bfloat16_t", "StT": "float", "Hv": "32", "Hk": "16", "Dk": str(dk), "Dv": "128"},
                buf_overrides=gdn_ov,
            )
    # fs-p8gt: NemoChonk GDP R=3 TG-staged FP32-decay, 3-stream wide_residual, NaN-safe clamped_squared_relu(16)
    for tag, mtype in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
        tr_pairs = ((1, 1), (4, 1), (8, 0), (8, 1)) if tag == "bf16" else ((1, 1), (8, 1))
        gdp_ov = {
            "q_tok": f"const device {mtype}*",
            "k_exp": f"const device {mtype}*",
            "v_exp": f"const device {mtype}*",
            "g_tok": "const device float*",
            "beta_exp": "const device float*",
            "state_in": "const device float*",
            "dims": "const device int*",
            "y": f"device {mtype}*",
            "state_out": "device float*",
        }
        for tr, has_st in tr_pairs:
            ctx.capture_one(
                f"gdp_r3_vec_tg_fp32_{tag}_tr{tr}_s{has_st}",
                gdn,
                lambda: gdn._get_gdp_r3_vec_tg_kernel(),
                hot_path="NemoChonk GDP R=3 vectorized TG-staged prefill/decode (fs-p8gt)",
                t_metal=mtype,
                template_defs={
                    "InT": mtype,
                    "Dk": "128",
                    "Dv": "64",
                    "Hk": "24",
                    "Hv": "24",
                    "R": "3",
                    "TG_DV": "16",
                    "TILE_ROWS": str(tr),
                    "HAS_STATE": str(has_st),
                },
                buf_overrides=gdp_ov,
            )
        wr_ov = {
            "streams": f"const device {mtype}*",
            "update": f"const device {mtype}*",
            "read_logit": "const device float*",
            "retention_logit": "const device float*",
            "write_logit": "const device float*",
            "read_logit_a": "const device float*",
            "read_logit_b": "const device float*",
            "norm_weight": f"const device {mtype}*",
            "norm_weight_a": f"const device {mtype}*",
            "norm_weight_b": f"const device {mtype}*",
            "fparams": "const device float*",
            "out": f"device {mtype}*",
            "streams_out": f"device {mtype}*",
            "out_a": f"device {mtype}*",
            "out_b": f"device {mtype}*",
        }
        ctx.capture_one(
            f"wide_residual_read_norm_{tag}",
            gdn,
            lambda: gdn._get_wide_residual_read_norm_kernel(),
            hot_path="NemoChonk 3-stream wide_residual read + RMSNorm (fs-p8gt)",
            t_metal=mtype,
            template_defs={"InT": mtype, "D_DIM": "3072"},
            buf_overrides=wr_ov,
            precision_contract=("no_fast_exp",),
        )
        ctx.capture_one(
            f"wide_residual_write_{tag}",
            gdn,
            lambda: gdn._get_wide_residual_write_kernel(),
            hot_path="NemoChonk 3-stream wide_residual retention-gated write (fs-p8gt)",
            t_metal=mtype,
            template_defs={"InT": mtype, "D_DIM": "3072"},
            buf_overrides=wr_ov,
            precision_contract=("no_fast_exp",),
        )
        ctx.capture_one(
            f"wide_residual_write_dual_read_norm_{tag}",
            gdn,
            lambda: gdn._get_wide_residual_write_dual_read_norm_kernel(),
            hot_path="NemoChonk 3-stream wide_residual write + dual read + RMSNorm (fs-p8gt)",
            t_metal=mtype,
            template_defs={"InT": mtype, "D_DIM": "3072"},
            buf_overrides=wr_ov,
            precision_contract=("no_fast_exp",),
        )
        ctx.capture_one(
            f"clamped_squared_relu_nan_safe_{tag}",
            gdn,
            lambda: gdn._get_clamped_squared_relu_kernel(),
            hot_path="NemoChonk NaN-safe clamped_squared_relu(16) (fs-p8gt / fs-snqf)",
            t_metal=mtype,
            template_defs={"InT": mtype},
            buf_overrides={
                "x": f"const device {mtype}*",
                "fparams": "const device float*",
                "dims": "const device int*",
                "out": f"device {mtype}*",
            },
            precision_contract=_ACT_GEGLU_CONTRACTS,
        )


def _collect_fast_shared_kv_sketch(ctx: _CollectorCtx) -> None:
    from fast_shared import kv_sketch as ks

    ks_ov = {
        "Q": "const device bfloat16_t*",
        "K": "const device bfloat16_t*",
        "V": "const device bfloat16_t*",
        "Kw": "const device uint*",
        "Vw": "const device uint*",
        "Ks": "const device bfloat16_t*",
        "Kb": "const device bfloat16_t*",
        "Vs": "const device bfloat16_t*",
        "Vb": "const device bfloat16_t*",
        "K_i8": "const device int8_t*",
        "V_i8": "const device int8_t*",
        "K_s": "const device half*",
        "V_s": "const device half*",
        "K_pre": "const device bfloat16_t*",
        "V_pre": "const device bfloat16_t*",
        "Ks_doc": "const device bfloat16_t*",
        "Vs_doc": "const device bfloat16_t*",
        "V_sys": "const device bfloat16_t*",
        "V_doc": "const device bfloat16_t*",
        "V_doc_i8": "const device int8_t*",
        "V_doc_s": "const device half*",
        "W_kn": "const device bfloat16_t*",
        "inv_freq": "const device float*",
        "blocks": "const device int*",
        "slots": "const device int*",
        "ends": "const device int*",
        "padding": "const device int*",
        "params": "const device int*",
        "fparams": "const device float*",
        "scale": "const device float*",
        "o_part": "device float*",
        "m_part": "device float*",
        "l_part": "device float*",
        "o_out": "device float*",
        "m_out": "device float*",
        "l_out": "device float*",
        "out": "device bfloat16_t*",
        "lse": "device float*",
        "codes": "device uint*",
        "codes_in": "const device uint*",
        "keys_u64": "const device ulong*",
        "keys_u32": "const device uint*",
        "scores": "device float*",
        "pre_scores": "const device half*",
        "q_prep": "device float*",
        "q_in": "const device float*",
        "q_planes": "const device ulong*",
        "q_meta": "const device float*",
        "q_ab": "const device float*",
        "kv_ord16": "device ushort*",
        "hist": "device uint*",
        "bnd": "device int*",
        "out_idx": "device int*",
        "complete": "const device int*",
        "survivors": "const device int*",
        "slot_ids": "const device uint*",
        "positions": "const device uint*",
        "start_idxs": "const device uint*",
        "pos_offsets": "const device uint*",
        "valid_lens": "const device uint*",
        "pre_valid_lens": "const device uint*",
        "slot_lengths": "const device uint*",
        "cfg": "const device uint*",
        "slice_cfg": "const device uint*",
        "c_pre": "const device float*",
        "mus": "const device float*",
        "e0s": "const device float*",
        "s_heads": "const device float*",
        "r_base_pad_f16": "const device half*",
        "r_eff_f16": "const device half*",
        "out_u64": "device ulong*",
        "out_u32": "device uint*",
    }
    ctx.capture_one(
        "splitk_reduce_d256_sp8",
        ks,
        lambda: ks._build_splitk_reduce_kernel(256, 8),
        hot_path="SketchKVCache Split-K reduce",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_th_d256_gqa8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_kernel(256, 8, "th", 4),
        hot_path="SketchKVCache sparse gather 4D",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_ht_q4_gqa8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_quant_ht_kernel(8, 4, 4),
        hot_path="SketchKVCache sparse gather Q4",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_th_qsa_blk_gqa8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_th_qsa_blocks_kernel(8, 4, 8),
        hot_path="SketchKVCache QSA blocks",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_th_qsa_batched_q4",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_th_qsa_blocks_batched_kernel(8, 4, 8, 4, False),
        hot_path="SketchKVCache QSA batched Q4",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "splitk_reduce_qsa_win_gqa8",
        ks,
        lambda: ks._build_splitk_reduce_qsa_bf16_win_kernel(8, 4, 8, False),
        hot_path="SketchKVCache QSA window reduce",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "defl240_hist11_stage1_gqa8",
        ks,
        lambda: ks._build_defl240_hist11_stage1_kernel(8, ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache defl240 Stage-1",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "hist11_compact_split",
        ks,
        lambda: ks._build_hist11_compact_split_kernel(),
        hot_path="SketchKVCache Hist11 compact split",
        t_metal="uint",
        buf_overrides={
            "kv_ord16": "const device ushort*",
            "hist": "const device uint*",
            "cfg": "const device uint*",
            "split_strict": "device int*",
            "split_bnd_idx": "device int*",
            "split_bnd_ord": "device ushort*",
            "split_cnt": "device uint*",
            "bnd_meta": "device uint*",
        },
    )
    ctx.capture_one(
        "hist11_bnd_finalize",
        ks,
        lambda: ks._build_hist11_bnd_finalize_kernel(),
        hot_path="SketchKVCache Hist11 boundary finalize",
        t_metal="uint",
        buf_overrides={
            "split_strict": "const device int*",
            "split_bnd_idx": "const device int*",
            "split_bnd_ord": "const device ushort*",
            "split_cnt": "const device uint*",
            "bnd_meta": "const device uint*",
            "survivors_out": "device int*",
        },
    )
    ctx.capture_one(
        "defl496_notrig_hist11_stage1_gqa4",
        ks,
        lambda: ks._build_defl496_notrig_hist11_stage1_kernel(4, 4, 2),
        hot_path="SketchKVCache defl496 Stage-1",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={**ks_ov, "q_planes": "const device uint*"},
    )
    # B=1 unbatched + B>1 batched SketchKVCache / SketchKVCacheD512 kernels (fs-qmbh)
    ctx.capture_one(
        "encode_keys_defl240",
        ks,
        lambda: ks._build_encode_keys_defl240_gpu_kernel(ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache B=1 defl240 GPU encoder",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "encode_keys_defl240_batched",
        ks,
        lambda: ks._build_encode_keys_defl240_batched_gpu_kernel(ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache B>1 defl240 GPU encoder",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "encode_keys_defl128_batched",
        ks,
        lambda: ks._build_encode_keys_defl128_batched_gpu_kernel(ks.ROPE_LLAMA31_D128),
        hot_path="SketchKVCache B>1 defl128 GPU encoder",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "encode_keys_defl496_batched",
        ks,
        lambda: ks._build_encode_keys_defl496_batched_gpu_kernel(),
        hot_path="SketchKVCacheD512 B>1 defl496 GPU encoder",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "q_prep_defl240_batched",
        ks,
        lambda: ks._build_q_prep_defl240_batched_kernel(8, ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache B>1 defl240 query prep",
        t_metal="bfloat16_t",
        buf_overrides={**ks_ov, "q_planes": "device ulong*", "q_meta": "device float*", "q_ab": "device float*"},
    )
    ctx.capture_one(
        "q_prep_defl128_batched",
        ks,
        lambda: ks._build_q_prep_defl128_batched_kernel(4),
        hot_path="SketchKVCache B>1 defl128 query prep",
        t_metal="bfloat16_t",
        buf_overrides={**ks_ov, "q_planes": "device ulong*", "q_meta": "device float*", "q_ab": "device float*"},
    )
    ctx.capture_one(
        "q_prep_defl496_batched",
        ks,
        lambda: ks._build_q_prep_defl496_batched_kernel(4, 4, False),
        hot_path="SketchKVCacheD512 B>1 defl496 query prep",
        t_metal="bfloat16_t",
        buf_overrides={**ks_ov, "q_planes": "device uint*", "q_meta": "device float*"},
    )
    ctx.capture_one(
        "defl240_hist11_stage1_batched",
        ks,
        lambda: ks._build_defl240_hist11_stage1_batched_kernel(8, ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache B>1 defl240 Stage-1",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "defl128_hist11_stage1_batched",
        ks,
        lambda: ks._build_defl128_hist11_stage1_batched_kernel(4, ks.ROPE_LLAMA31_D128),
        hot_path="SketchKVCache B>1 defl128 Stage-1",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "defl496_notrig_hist11_stage1_batched",
        ks,
        lambda: ks._build_defl496_notrig_hist11_stage1_batched_kernel(4, 4, 2),
        hot_path="SketchKVCacheD512 B>1 defl496 Stage-1",
        t_metal="bfloat16_t",
        buf_overrides={**ks_ov, "q_planes": "const device uint*"},
    )
    ctx.capture_one(
        "fp16_prefix_ord16_hist",
        ks,
        lambda: ks._build_fp16_prefix_ord16_hist_kernel(8),
        hot_path="SketchKVCache B>1 shared-prefix hist",
        t_metal="half",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "hist11_compact_split_batched_single",
        ks,
        lambda: ks._build_hist11_compact_split_batched_kernel(two_zone=False),
        hot_path="SketchKVCache B>1 Hist11 compact single",
        t_metal="uint",
        buf_overrides={
            "kv_ord16": "const device ushort*",
            "hist": "const device uint*",
            "slot_lengths": "const device uint*",
            "cfg": "const device uint*",
            "split_strict": "device int*",
            "split_bnd_idx": "device int*",
            "split_bnd_ord": "device ushort*",
            "split_cnt": "device uint*",
            "bnd_meta": "device uint*",
        },
    )
    ctx.capture_one(
        "hist11_compact_split_batched_twozone",
        ks,
        lambda: ks._build_hist11_compact_split_batched_kernel(two_zone=True),
        hot_path="SketchKVCache B>1 Hist11 compact two-zone",
        t_metal="uint",
        buf_overrides={
            "ord16_pre": "const device ushort*",
            "hist_pre": "const device uint*",
            "ord16_suf": "const device ushort*",
            "hist_suf": "const device uint*",
            "slot_lengths": "const device uint*",
            "cfg": "const device uint*",
            "split_strict": "device int*",
            "split_bnd_idx": "device int*",
            "split_bnd_ord": "device ushort*",
            "split_cnt": "device uint*",
            "bnd_meta": "device uint*",
        },
    )
    ctx.capture_one(
        "sparse_gather_4d_th_batched",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_batched_kernel(256, 8, "th", 4),
        hot_path="SketchKVCache B>1 sparse gather 4D",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_quant_ht_batched",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_quant_ht_batched_kernel(256, 8, 4, 0.0625, 4, False),
        hot_path="SketchKVCache B>1 sparse gather Q4",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_d512_kvi8_th_batched",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_d512_kvi8_th_batched_kernel(4, 0.044194, 4, 4, False),
        hot_path="SketchKVCacheD512 B>1 kv_i8 gather",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={**ks_ov, "K": "const device int8_t*", "V": "const device int8_t*"},
    )
    ctx.capture_one(
        "sparse_gather_4d_d512_v_only_batched",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_d512_v_only_batched_kernel(4, 0.044194, 128, False, 4, 4, False),
        hot_path="SketchKVCacheD512 B>1 V-only gather",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    # D512 <= 16,384 B TG SRAM variants (fs-qmbh B)
    ctx.capture_one(
        "kv_sketch_d512_bf16_sg8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_d512_bf16_kernel(4, "th", 0.044194, 4, 8),
        hot_path="SketchKVCacheD512 BF16 sg8 gather (<=14400B TG)",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "kv_sketch_d512_kvi8_th_sg8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_d512_kvi8_th_kernel(4, 0.044194, 4, 8, 1),
        hot_path="SketchKVCacheD512 kv_i8 TH sg8 qh1 gather (<=14400B TG)",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={**ks_ov, "K": "const device int8_t*", "V": "const device int8_t*"},
    )
    ctx.capture_one(
        "kv_sketch_d512_kvi8_th_sg4_qh2",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_d512_kvi8_th_kernel(4, 0.044194, 4, 4, 2),
        hot_path="SketchKVCacheD512 kv_i8 TH sg4 qh2 gather (<=12352B TG)",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={**ks_ov, "K": "const device int8_t*", "V": "const device int8_t*"},
    )
    ctx.capture_one(
        "kv_sketch_d512_kvi8_batched_sg8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_d512_kvi8_th_batched_kernel(4, 0.044194, 4, 8, False),
        hot_path="SketchKVCacheD512 B>1 kv_i8 sg8 gather (<=14400B TG)",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={**ks_ov, "K": "const device int8_t*", "V": "const device int8_t*"},
    )
    ctx.capture_one(
        "kv_sketch_d512_vonly_batched_sg8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_d512_v_only_batched_kernel(4, 0.044194, 128, False, 4, 8, False),
        hot_path="SketchKVCacheD512 B>1 V-only sg8 gather (<=14400B TG)",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "kv_sketch_encode_keys_defl496_notrig",
        ks,
        lambda: ks._build_encode_keys_defl496_notrig_gpu_kernel(),
        hot_path="SketchKVCacheD512 Defl496 notrig key encoder",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "kv_sketch_q_prep_defl128_llama64_gqa4",
        ks,
        lambda: ks._build_q_composed_defl128_llama64_prep_kernel(4),
        hot_path="SketchKVCache composed Defl128 Llama64 query prep",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **ks_ov,
            "q_planes": "device ulong*",
            "q_meta": "device float*",
            "q_ab": "device float*",
        },
    )
    ctx.capture_one(
        "kv_sketch_q_prep_defl240_shift_gqa4",
        ks,
        lambda: ks._build_q_prep_defl240_shift_kernel(4, ks.ROPE_QWEN35_D256, 2048),
        hot_path="SketchKVCache Defl240 shift query prep",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **ks_ov,
            "q_planes": "device ulong*",
            "q_meta": "device float*",
            "q_ab": "device float*",
        },
    )
    ctx.capture_one(
        "kv_sketch_q_prep_defl496_notrig_gqa8",
        ks,
        lambda: ks._build_q_prep_defl496_notrig_kernel(8, 4),
        hot_path="SketchKVCacheD512 Defl496 notrig query prep",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **ks_ov,
            "q_planes": "device ulong*",
            "q_meta": "device float*",
        },
    )
    ctx.capture_one(
        "kv_sketch_score_comp_defl128_llama64_gqa4",
        ks,
        lambda: ks._build_score_composed_defl128_llama64_kernel(4),
        hot_path="SketchKVCache composed Defl128 Llama64 scorer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **ks_ov,
            "q_planes": "const device ulong*",
            "q_meta": "const device float*",
            "q_ab": "const device float*",
        },
    )
    ctx.capture_one(
        "kv_sketch_score_comp_defl240_gqa4",
        ks,
        lambda: ks._build_score_composed_defl240_kernel(4),
        hot_path="SketchKVCache composed Defl240 scorer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **ks_ov,
            "q_planes": "const device ulong*",
            "q_meta": "const device float*",
            "q_ab": "const device float*",
        },
    )


def _collect_fast_search_metal_topk(ctx: _CollectorCtx) -> None:
    from fast_search.backends import metal_topk as tm

    for stable in (False, True):
        ctx.capture_one(
            "hist11_fp16bin_topk_f32_1tg" + ("_stable" if stable else ""),
            tm,
            lambda stable=stable: tm._build_hist11_fp16bin_topk_f32_kernel(stable_ties=stable),
            hot_path="Hist11Exact Top-K",
            t_metal="float",
            buf_overrides={
                "scores": "const device float*",
                "complete": "const device int*",
                "cfg": "const device uint*",
                "blocks": "device int*",
            },
        )
    ctx.capture_many(
        tm,
        lambda: tm._build_multitg_topk_kernels(),
        hot_path="Hist11Exact Multi-TG Top-K",
        t_metal="float",
        buf_overrides={
            "scores": "const device float*",
            "complete": "const device int*",
            "cfg": "const device uint*",
            "part_hist": "device uint*",
            "part_offs": "device uint*",
            "row_meta": "device uint*",
            "blocks_in": "device int*",
            "bnd_idx": "device int*",
            "bnd_ord": "device uint*",
            "bnd_mm": "device uint*",
            "blocks": "device int*",
        },
        per_name_overrides={
            "fast_search_hist11_mtg_d2_offsets": {
                "buf_overrides": {"part_hist": "const device uint*"},
            },
            "fast_search_hist11_mtg_d3_scatter": {
                "buf_overrides": {
                    "row_meta": "const device uint*",
                    "part_offs": "const device uint*",
                },
            },
            "fast_search_hist11_mtg_d4_resolve": {
                "buf_overrides": {
                    "row_meta": "const device uint*",
                    "blocks_in": "const device int*",
                    "bnd_idx": "const device int*",
                    "bnd_ord": "const device uint*",
                    "bnd_mm": "const device uint*",
                },
            },
        },
    )


def _collect_fast_shared_subspace_adapter(ctx: _CollectorCtx) -> None:
    from fast_shared import subspace_adapter as sa

    ctx.capture_many(
        sa,
        lambda: sa._get_residual_norm_clamp_ops(),
        hot_path="Subspace residual norm clamp fwd/bwd",
        t_metal="bfloat16_t",
        template_defs={"T_D": "bfloat16_t", "T_Y": "bfloat16_t"},
        buf_overrides={
            "delta": "const device bfloat16_t*",
            "y_base": "const device bfloat16_t*",
            "grad_out": "const device bfloat16_t*",
            "params": "const device uint*",
            "fparams": "const device float*",
            "out": "device bfloat16_t*",
            "grad_delta": "device bfloat16_t*",
        },
    )
    if hasattr(sa, "_get_rms_normalize_ops"):
        ctx.capture_many(
            sa,
            lambda: sa._get_rms_normalize_ops(),
            hot_path="Subspace fused RMS-norm fwd/bwd (fs-0z0j)",
            t_metal="bfloat16_t",
            template_defs={"T_X": "bfloat16_t", "T_G": "bfloat16_t"},
            buf_overrides={
                "x": "const device bfloat16_t*",
                "grad_out": "const device bfloat16_t*",
                "params": "const device uint*",
                "fparams": "const device float*",
                "out": "device bfloat16_t*",
                "grad_x": "device bfloat16_t*",
            },
        )


def _collect_fast_shared_moe_router_metal(ctx: _CollectorCtx) -> None:
    from fast_shared import moe_router_metal as mr

    for with_bias in (False, True):
        ctx.capture_one(
            f"moe_router_fp32_bias{int(with_bias)}",
            mr,
            lambda wb=with_bias: mr._get_kernel(wb),
            hot_path="FP32 MoE router GEMV",
            t_metal="bfloat16_t",
            template_defs={"IT": "bfloat16_t", "WT": "bfloat16_t"},
            buf_overrides={
                "x": "const device bfloat16_t*",
                "gate_w": "const device bfloat16_t*",
                "bias": "const device float*",
                "logits": "device float*",
            },
        )


def _collect_fast_shared_moe_qmv_metal(ctx: _CollectorCtx) -> None:
    from fast_shared import moe_qmv_metal as mq

    mq_ov = {
        "x": "const device bfloat16_t*",
        "w_q4": "const device uint*",
        "s_q4": "const device bfloat16_t*",
        "b_q4": "const device bfloat16_t*",
        "w_q3": "const device uint*",
        "s_q3": "const device bfloat16_t*",
        "b_q3": "const device bfloat16_t*",
        "expert_ids": "const device uint*",
        "n_hot_buf": "const device uint*",
        "out": "device bfloat16_t*",
    }
    for bits in (3, 4):
        ctx.capture_one(
            f"moe_qmv_unif_{bits}b_2048x1024",
            mq,
            lambda bits=bits: mq._build_uniform_qmv_kernel(2048, 1024, bits),
            hot_path="MoE Q3/Q4 uniform QMV",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=mq_ov,
        )
        ctx.capture_one(
            f"moe_qmv_unif_gu_{bits}b_2048x512",
            mq,
            lambda bits=bits: mq._build_uniform_gate_up_act_kernel(2048, 512, bits),
            hot_path="MoE fused gate+up+SiLU",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=mq_ov,
            precision_contract=_ACT_SAFE_CONTRACTS,
        )
        ctx.capture_one(
            f"moe_qmv_unif_gu_geglu_{bits}b_2816x704",
            mq,
            lambda bits=bits: mq._build_uniform_gate_up_act_kernel(2816, 704, bits, act="geglu"),
            hot_path="MoE fused gate+up+GeGLU (m <= 16, Gemma-4)",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=mq_ov,
            precision_contract=_ACT_GEGLU_CONTRACTS,
        )
    ctx.capture_one(
        "moe_qmv_mixed_2048x1024",
        mq,
        lambda: mq._build_mixed_qmv_kernel(2048, 1024),
        hot_path="MoE mixed Q4|Q3 QMV",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=mq_ov,
    )
    ctx.capture_one(
        "moe_qmv_mixed_gu_2048x512",
        mq,
        lambda: mq._build_mixed_gate_up_act_kernel(2048, 512),
        hot_path="MoE mixed Q4|Q3 fused gate+up+SiLU",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=mq_ov,
        precision_contract=_ACT_SAFE_CONTRACTS,
    )
    ctx.capture_one(
        "moe_qmv_mixed_gu_geglu_2816x704",
        mq,
        lambda: mq._build_mixed_gate_up_act_kernel(2816, 704, act="geglu"),
        hot_path="MoE mixed Q4|Q3 fused gate+up+GeGLU (m <= 16, Gemma-4)",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=mq_ov,
        precision_contract=_ACT_GEGLU_CONTRACTS,
    )
    ov_st = {
        "expert_ids": "const device uint*",
        "params": "const device uint*",
        "order": "device uint*",
        "tile_meta": "device uint*",
        "tile_count": "device uint*",
    }
    ov_bt4 = {
        **mq_ov,
        "order": "const device uint*",
        "tile_meta": "const device uint*",
        "tile_count": "const device uint*",
        "n_hot_buf": "const device uint*",
    }
    for n_pad in (64, 256, 512, 1024):
        ctx.capture_one(
            f"moe_sort_tile_p{n_pad}_m9",
            mq,
            lambda n_pad=n_pad: mq._build_bt4_sort_tile_kernel(n_pad, mma_min=9),
            hot_path="MoE bt4/Zipf-Split bitonic sort-tile (fs-zku3)",
            t_metal="uint",
            buf_overrides=ov_st,
        )
    for tag, k_dim, i_dim, act in (("qwen4", 2048, 512, "silu"), ("gemma4", 2816, 704, "geglu")):
        act_contract = _ACT_GEGLU_CONTRACTS if act == "geglu" else _ACT_SAFE_CONTRACTS
        for btag, bits in (("q4", 4), ("q3", 3), ("mix", (4, 3))):
            ctx.capture_one(
                f"moe_bt4_gu_{tag}_{btag}",
                mq,
                lambda k_dim=k_dim, i_dim=i_dim, bits=bits, act=act: mq._build_bt4_gate_up_act_kernel(
                    k_dim, i_dim, bits, act=act, lhs_div=8
                ),
                hot_path="MoE bt4 sparse-grouped gate+up+act (fs-zku3)",
                t_metal="bfloat16_t",
                buf_overrides=ov_bt4,
                precision_contract=act_contract,
            )
            ctx.capture_one(
                f"moe_bt4_dn_{tag}_{btag}",
                mq,
                lambda k_dim=k_dim, i_dim=i_dim, bits=bits: mq._build_bt4_down_scatter_kernel(
                    i_dim, k_dim, bits
                ),
                hot_path="MoE bt4 sparse-grouped down scatter (fs-zku3)",
                t_metal="bfloat16_t",
                buf_overrides=ov_bt4,
            )
            ctx.capture_one(
                f"moe_zsplit_gu_{tag}_{btag}",
                mq,
                lambda k_dim=k_dim, i_dim=i_dim, bits=bits, act=act: mq._build_zipf_split_bk64_kernel(
                    k_dim, 0, bits, is_gu_fused=True, interm_dim=i_dim, act=act, lhs_div=8
                ),
                hot_path="MoE Zipf-Split BK=64 gate+up+act (fs-zku3)",
                t_metal="bfloat16_t",
                buf_overrides=ov_bt4,
                precision_contract=act_contract,
            )
            ctx.capture_one(
                f"moe_zsplit_dn_{tag}_{btag}",
                mq,
                lambda k_dim=k_dim, i_dim=i_dim, bits=bits: mq._build_zipf_split_bk64_kernel(
                    i_dim, k_dim, bits, is_gu_fused=False, lhs_div=1, scatter_out=True
                ),
                hot_path="MoE Zipf-Split BK=64 down scatter (fs-zku3)",
                t_metal="bfloat16_t",
                buf_overrides=ov_bt4,
            )


def _collect_fast_shared_moe_xort_mixed_metal(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import moe_xort_mixed_metal as omx

    base_ov = {
        "x": "const device bfloat16_t*",
        "packed": "const device uint*",
        "meta": "const device uint*",
        "pal_dev": "const device half*",
        "w_hot": "const device uint*",
        "bias": "const device half*",
        "lhs_indices": "const device uint*",
        "rhs_indices": "const device uint*",
        "params": "const device uint*",
        "out": "device bfloat16_t*",
    }
    ctx.capture_one(
        "omx_xort_prefill_4x4", omx, lambda: omx._get_four_token_prefill_kernel(mx),
        hot_path="GPT-OSS 20B M4 Pro dense expert prefill", min_gpu_generation="apple9",
        t_metal="half",
        buf_overrides={"x": "const device half*", "weights": "const device half*",
                       "lhs": "const device uint*", "groups": "const device uint*",
                       "params": "const device uint*", "out": "device half*"},
    )
    ctx.capture_one(
        "omx_xort_decode_routes", omx, lambda: omx._get_decode_routes_kernel(mx),
        hot_path="oMX-XORT grouped decode (M_tasks <= 64)", min_gpu_generation="apple9",
        buf_overrides={"rhs_indices": "const device uint*", "params": "const device uint*",
                       "routes": "device uint*"},
    )
    ctx.capture_one(
        "omx_xort_decode_routes_256", omx, lambda: omx._get_decode_routes_kernel(mx, wide=True),
        hot_path="oMX-XORT wide grouped decode (64 < M_tasks <= 256)", min_gpu_generation="apple9",
        buf_overrides={"rhs_indices": "const device uint*", "params": "const device uint*",
                       "routes": "device uint*"},
    )
    for wide_routes in (False, True):
        w_lbl = "_w256" if wide_routes else ""
        w_desc = " wide" if wide_routes else ""
        for has_bias, fused in ((False, False), (False, True), (True, False), (True, True)):
            ctx.capture_one(
                f"omx_xort_grouped_decode_bias{int(has_bias)}_act{int(fused)}{w_lbl}", omx,
                lambda has_bias=has_bias, fused=fused, wide_routes=wide_routes: (
                    omx._get_grouped_decode_qmv_kernel(mx, has_bias, fused, wide_routes=True)
                    if wide_routes
                    else omx._get_grouped_decode_qmv_kernel(mx, has_bias, fused)
                ),
                hot_path=f"oMX-XORT{w_desc} grouped decode", min_gpu_generation="apple9",
                t_metal="half", template_defs={"T": "half"},
                buf_overrides={**base_ov, "x": "const device half*", "out": "device half*",
                               "routes": "const device uint*", "bias": "const device bfloat16_t*"},
                precision_contract=_ACT_SAFE_CONTRACTS if fused else None,
            )
        for act_f16 in ("swiglu", "geglu"):
            for has_bias in (False, True):
                ctx.capture_one(
                    f"omx_xort_grouped_decode_{act_f16}_bias{int(has_bias)}_act1_f16{w_lbl}", omx,
                    lambda has_bias=has_bias, act_f16=act_f16, wide_routes=wide_routes: omx._get_grouped_decode_qmv_kernel(
                        mx, has_bias, True, hot_format="none", has_cold=True, act=act_f16,
                        wide_routes=wide_routes,
                    ),
                    hot_path=f"oMX-XORT{w_desc} grouped decode (half swiglu/geglu)", min_gpu_generation="apple9",
                    t_metal="half", template_defs={"T": "half"},
                    buf_overrides={**base_ov, "x": "const device half*", "out": "device half*",
                                   "routes": "const device uint*", "bias": "const device bfloat16_t*"},
                    precision_contract=_ACT_GEGLU_CONTRACTS if act_f16 == "geglu" else _ACT_SAFE_CONTRACTS,
                )
        for hf_g, has_cold_g in (
            ("none", True),
            ("mxfp4", True),
            ("affine_q4_g64", True),
            ("xort3_g128", True),
            ("xort3_g128", False),
        ):
            ov_g = {**base_ov, "routes": "const device uint*"}
            if hf_g == "mxfp4":
                ov_g["s_hot"] = "const device uchar*"
            elif hf_g == "affine_q4_g64":
                ov_g["s_hot"] = "const device bfloat16_t*"
                ov_g["b_hot"] = "const device bfloat16_t*"
            elif hf_g == "xort3_g128":
                ov_g["s_hot"] = "const device uint*"
                ov_g["pal3_dev"] = "const device half*"
            hc_lbl = "" if has_cold_g else "_hc0"
            for fused_g, act_g in (
                (False, "clamped_swiglu"),
                (True, "clamped_swiglu"),
                (True, "swiglu"),
                (True, "geglu"),
            ):
                for hb_g in (False, True):
                    act_lbl = f"_{act_g}" if fused_g else ""
                    ctx.capture_one(
                        f"omx_xort_gdec_{hf_g}{hc_lbl}{act_lbl}_b{int(hb_g)}_f{int(fused_g)}_bf16{w_lbl}",
                        omx,
                        lambda hf_g=hf_g, has_cold_g=has_cold_g, fused_g=fused_g, act_g=act_g, hb_g=hb_g, wide_routes=wide_routes: omx._get_grouped_decode_qmv_kernel(
                            mx,
                            hb_g,
                            fused_g,
                            hot_format=hf_g,
                            has_cold=has_cold_g,
                            act=act_g,
                            dtype_tag="bf16" if hf_g == "affine_q4_g64" else "",
                            wide_routes=wide_routes,
                        ),
                        hot_path=f"oMX-XORT B_tile=4 mixed/uniform{w_desc} grouped decode",
                        min_gpu_generation="apple9",
                        t_metal="bfloat16_t",
                        template_defs={"T": "bfloat16_t"},
                        buf_overrides=ov_g,
                        precision_contract=(
                            (_ACT_GEGLU_CONTRACTS if act_g == "geglu" else _ACT_SAFE_CONTRACTS) if fused_g else None
                        ),
                    )
    for depth in (12, 14):
        for hf in ("none", "mxfp4", "affine_q4_g64", "xort3_g128"):
            ov = dict(base_ov)
            tdefs = {"T": "bfloat16_t", "ScalarT": "half"}
            if hf == "mxfp4":
                ov["s_hot"] = "const device uchar*"
            elif hf == "affine_q4_g64":
                ov["s_hot"] = "const device bfloat16_t*"
                ov["b_hot"] = "const device bfloat16_t*"
                tdefs["ScaleT"] = "bfloat16_t"
            elif hf == "xort3_g128":
                ov["s_hot"] = "const device uint*"
                ov["pal3_dev"] = "const device half*"
            hc_opts = (True, False) if (hf == "xort3_g128" or (hf != "none" and depth == 12)) else (True,)
            for has_cold in hc_opts:
                hc_lbl = "" if has_cold else "_hc0"
                for km in (False, True):
                    ctx.capture_one(
                        f"omx_xort_qmv_L{depth}_{hf}{hc_lbl}_m{int(km)}_bf16",
                        omx,
                        lambda depth=depth, hf=hf, km=km, has_cold=has_cold: omx._get_omx_xort_qmv_kernel(
                            mx,
                            L=depth,
                            hot_format=hf,
                            k_lanes=8,
                            rn=2,
                            tg_simds=2,
                            k_mod64=km,
                            has_bias=True,
                            dtype_tag="bf16_f16",
                            has_cold=has_cold,
                        ),
                        hot_path=(
                            "oMX-XORT Mixed Hot+XORT MoE QMV"
                            if (has_cold or hf == "xort3_g128")
                            else "oMX-XORT Predicated Hot-Only MoE QMV (fs-3qcz)"
                        ),
                        t_metal="bfloat16_t",
                        template_defs=tdefs,
                        buf_overrides=ov,
                    )
                for act in ("clamped_swiglu", "swiglu", "geglu"):
                    ctx.capture_one(
                        f"omx_xort_fgu_L{depth}_{hf}{hc_lbl}_{act}_split_bf16",
                        omx,
                        lambda depth=depth, hf=hf, act=act, has_cold=has_cold: omx._get_omx_xort_fused_gu_act_kernel(
                            mx,
                            L=depth,
                            hot_format=hf,
                            act=act,
                            gu_layout="split",
                            k_lanes=8,
                            tg_simds=2,
                            k_mod64=True,
                            has_bias=True,
                            dtype_tag="bf16_f16",
                            has_cold=has_cold,
                        ),
                        hot_path=(
                            "oMX-XORT Mixed Hot+XORT Fused Gate-Up-Act"
                            if (has_cold or hf == "xort3_g128")
                            else "oMX-XORT Predicated Hot-Only Fused Gate-Up-Act (fs-3qcz)"
                        ),
                        t_metal="bfloat16_t",
                        template_defs=tdefs,
                        buf_overrides=ov,
                        precision_contract=_ACT_GEGLU_CONTRACTS if act == "geglu" else _ACT_SAFE_CONTRACTS,
                    )
    # fs-yu21 Part B: native half2/half4 FMA + 1 KiB pal_tg + tg_simds=4 oMX-Q4X2 / cold-none QMV & Fused GU
    h4_base_ov = {k: v for k, v in base_ov.items() if k != "pal_dev"}
    for depth in (12, 14, 16):
        for hf in ("affine_q4_g64", "mxfp4", "none"):
            dtag_x, tm = "bf16", "bfloat16_t"
            ov_h4 = {**h4_base_ov, "x": f"const device {tm}*", "out": f"device {tm}*"}
            tdefs_h4 = {"T": tm, "ScalarT": "half"}
            if hf == "mxfp4":
                ov_h4["s_hot"] = "const device uchar*"
                dtag_k = f"{dtag_x}_f16"
            elif hf == "affine_q4_g64":
                ov_h4["s_hot"] = f"const device {tm}*"
                ov_h4["b_hot"] = f"const device {tm}*"
                tdefs_h4["ScaleT"] = tm
                dtag_k = f"{dtag_x}_{dtag_x}_f16"
            else:
                dtag_k = f"{dtag_x}_f16"
            hc_h4_opts = (True, False) if (depth == 12 and hf != "none") else (True,)
            for has_cold_h4 in hc_h4_opts:
                hc_h4_lbl = "" if has_cold_h4 else "_hc0"
                # fs-0gto: cover ALL reachable half4 k_lanes in {4, 8, 16} across L={12,14,16}, m0/m1, and all acts
                h4_kls = (4, 8, 16)
                for kl_h4 in h4_kls:
                    for km in (True, False):
                        ctx.capture_one(
                            f"omx_xort_qmv_h4_L{depth}_{hf}{hc_h4_lbl}_kl{kl_h4}_rn2_m{int(km)}_{dtag_x}",
                            omx,
                            lambda depth=depth, hf=hf, kl_h4=kl_h4, km=km, dtag_k=dtag_k, has_cold_h4=has_cold_h4: omx._get_omx_xort_qmv_kernel(
                                mx,
                                L=depth,
                                hot_format=hf,
                                k_lanes=kl_h4,
                                rn=2,
                                tg_simds=4,
                                k_mod64=km,
                                has_bias=True,
                                dtype_tag=dtag_k,
                                has_cold=has_cold_h4,
                                half4_tg=True,
                            ),
                            hot_path=(
                                f"oMX-Q4X2 half4_tg QMV RN=2 kl={kl_h4} ({'fs-0gto' if kl_h4 != 16 else 'fs-yu21'})"
                                if has_cold_h4
                                else f"oMX-Q4X2 half4_tg QMV RN=2 kl={kl_h4} predicated hot-only ({'fs-0gto' if kl_h4 != 16 else 'fs-3qcz'})"
                            ),
                            t_metal=tm,
                            template_defs=tdefs_h4,
                            buf_overrides=ov_h4,
                        )
                        # Apple10-only wide-K RN=4 QMV (0 B spill on Apple10; never dispatched on Apple9)
                        ctx.capture_one(
                            f"omx_xort_qmv_h4_L{depth}_{hf}{hc_h4_lbl}_kl{kl_h4}_rn4_m{int(km)}_{dtag_x}",
                            omx,
                            lambda depth=depth, hf=hf, kl_h4=kl_h4, km=km, dtag_k=dtag_k, has_cold_h4=has_cold_h4: omx._get_omx_xort_qmv_kernel(
                                mx,
                                L=depth,
                                hot_format=hf,
                                k_lanes=kl_h4,
                                rn=4,
                                tg_simds=4,
                                k_mod64=km,
                                has_bias=True,
                                dtype_tag=dtag_k,
                                has_cold=has_cold_h4,
                                half4_tg=True,
                            ),
                            hot_path=(
                                f"oMX-Q4X2 half4_tg QMV RN=4 kl={kl_h4} Apple10 wide-K ({'fs-0gto' if kl_h4 != 16 else 'fs-yu21'})"
                                if has_cold_h4
                                else f"oMX-Q4X2 half4_tg QMV RN=4 kl={kl_h4} Apple10 wide-K predicated hot-only ({'fs-0gto' if kl_h4 != 16 else 'fs-3qcz'})"
                            ),
                            min_gpu_generation="apple10",
                            t_metal=tm,
                            template_defs=tdefs_h4,
                            buf_overrides=ov_h4,
                        )
                        for act in ("clamped_swiglu", "swiglu", "geglu"):
                            act_h4_contract = _ACT_GEGLU_CONTRACTS if act == "geglu" else _ACT_SAFE_CONTRACTS
                            ctx.capture_one(
                                f"omx_xort_fgu_h4_L{depth}_{hf}{hc_h4_lbl}_{act}_kl{kl_h4}_rp1_m{int(km)}_{dtag_x}",
                                omx,
                                lambda depth=depth, hf=hf, act=act, kl_h4=kl_h4, km=km, dtag_k=dtag_k, has_cold_h4=has_cold_h4: omx._get_omx_xort_fused_gu_act_kernel(
                                    mx,
                                    L=depth,
                                    hot_format=hf,
                                    act=act,
                                    gu_layout="split",
                                    k_lanes=kl_h4,
                                    tg_simds=4,
                                    k_mod64=km,
                                    has_bias=True,
                                    dtype_tag=dtag_k,
                                    has_cold=has_cold_h4,
                                    half4_tg=True,
                                    rn_pairs=1,
                                ),
                                hot_path=(
                                    f"oMX-Q4X2 half4_tg Fused GU+Act rp=1 kl={kl_h4} ({'fs-0gto' if kl_h4 != 16 else 'fs-yu21'})"
                                    if has_cold_h4
                                    else f"oMX-Q4X2 half4_tg Fused GU+Act rp=1 kl={kl_h4} predicated hot-only ({'fs-0gto' if kl_h4 != 16 else 'fs-3qcz'})"
                                ),
                                t_metal=tm,
                                template_defs=tdefs_h4,
                                buf_overrides=ov_h4,
                                precision_contract=act_h4_contract,
                            )
                            ctx.capture_one(
                                f"omx_xort_fgu_h4_L{depth}_{hf}{hc_h4_lbl}_{act}_kl{kl_h4}_rp2_m{int(km)}_{dtag_x}",
                                omx,
                                lambda depth=depth, hf=hf, act=act, kl_h4=kl_h4, km=km, dtag_k=dtag_k, has_cold_h4=has_cold_h4: omx._get_omx_xort_fused_gu_act_kernel(
                                    mx,
                                    L=depth,
                                    hot_format=hf,
                                    act=act,
                                    gu_layout="split",
                                    k_lanes=kl_h4,
                                    tg_simds=4,
                                    k_mod64=km,
                                    has_bias=True,
                                    dtype_tag=dtag_k,
                                    has_cold=has_cold_h4,
                                    half4_tg=True,
                                    rn_pairs=2,
                                ),
                                hot_path=(
                                    f"oMX-Q4X2 half4_tg Fused GU+Act rp=2 kl={kl_h4} Apple10 wide-K ({'fs-0gto' if kl_h4 != 16 else 'fs-yu21'})"
                                    if has_cold_h4
                                    else f"oMX-Q4X2 half4_tg Fused GU+Act rp=2 kl={kl_h4} Apple10 wide-K predicated hot-only ({'fs-0gto' if kl_h4 != 16 else 'fs-3qcz'})"
                                ),
                                min_gpu_generation="apple10",
                                t_metal=tm,
                                template_defs=tdefs_h4,
                                buf_overrides=ov_h4,
                                precision_contract=act_h4_contract,
                            )
                        # fs-bddf: compile-time k_has_tail=False (t0) zero-tail oMX-Q4X2 half4_tg QMV & Fused GU+Act
                        if km and has_cold_h4:
                            ctx.capture_one(
                                f"omx_xort_qmv_h4_L{depth}_{hf}_kl{kl_h4}_rn2_m1_t0_{dtag_x}",
                                omx,
                                lambda depth=depth, hf=hf, kl_h4=kl_h4, dtag_k=dtag_k: omx._get_omx_xort_qmv_kernel(
                                    mx,
                                    L=depth,
                                    hot_format=hf,
                                    k_lanes=kl_h4,
                                    rn=2,
                                    tg_simds=4,
                                    k_mod64=True,
                                    has_bias=True,
                                    dtype_tag=dtag_k,
                                    has_cold=True,
                                    half4_tg=True,
                                    k_has_tail=False,
                                ),
                                hot_path=f"oMX-Q4X2 half4_tg QMV RN=2 kl={kl_h4} t0 zero-tail (fs-bddf)",
                                t_metal=tm,
                                template_defs=tdefs_h4,
                                buf_overrides=ov_h4,
                            )
                            ctx.capture_one(
                                f"omx_xort_qmv_h4_L{depth}_{hf}_kl{kl_h4}_rn4_m1_t0_{dtag_x}",
                                omx,
                                lambda depth=depth, hf=hf, kl_h4=kl_h4, dtag_k=dtag_k: omx._get_omx_xort_qmv_kernel(
                                    mx,
                                    L=depth,
                                    hot_format=hf,
                                    k_lanes=kl_h4,
                                    rn=4,
                                    tg_simds=4,
                                    k_mod64=True,
                                    has_bias=True,
                                    dtype_tag=dtag_k,
                                    has_cold=True,
                                    half4_tg=True,
                                    k_has_tail=False,
                                ),
                                hot_path=f"oMX-Q4X2 half4_tg QMV RN=4 kl={kl_h4} Apple10 wide-K t0 zero-tail (fs-bddf)",
                                min_gpu_generation="apple10",
                                t_metal=tm,
                                template_defs=tdefs_h4,
                                buf_overrides=ov_h4,
                            )
                            for act in ("clamped_swiglu", "swiglu", "geglu"):
                                act_h4_contract = _ACT_GEGLU_CONTRACTS if act == "geglu" else _ACT_SAFE_CONTRACTS
                                ctx.capture_one(
                                    f"omx_xort_fgu_h4_L{depth}_{hf}_{act}_kl{kl_h4}_rp1_m1_t0_{dtag_x}",
                                    omx,
                                    lambda depth=depth, hf=hf, act=act, kl_h4=kl_h4, dtag_k=dtag_k: omx._get_omx_xort_fused_gu_act_kernel(
                                        mx,
                                        L=depth,
                                        hot_format=hf,
                                        act=act,
                                        gu_layout="split",
                                        k_lanes=kl_h4,
                                        tg_simds=4,
                                        k_mod64=True,
                                        has_bias=True,
                                        dtype_tag=dtag_k,
                                        has_cold=True,
                                        half4_tg=True,
                                        rn_pairs=1,
                                        k_has_tail=False,
                                    ),
                                    hot_path=f"oMX-Q4X2 half4_tg Fused GU+Act rp=1 kl={kl_h4} t0 zero-tail (fs-bddf)",
                                    t_metal=tm,
                                    template_defs=tdefs_h4,
                                    buf_overrides=ov_h4,
                                    precision_contract=act_h4_contract,
                                )
                                ctx.capture_one(
                                    f"omx_xort_fgu_h4_L{depth}_{hf}_{act}_kl{kl_h4}_rp2_m1_t0_{dtag_x}",
                                    omx,
                                    lambda depth=depth, hf=hf, act=act, kl_h4=kl_h4, dtag_k=dtag_k: omx._get_omx_xort_fused_gu_act_kernel(
                                        mx,
                                        L=depth,
                                        hot_format=hf,
                                        act=act,
                                        gu_layout="split",
                                        k_lanes=kl_h4,
                                        tg_simds=4,
                                        k_mod64=True,
                                        has_bias=True,
                                        dtype_tag=dtag_k,
                                        has_cold=True,
                                        half4_tg=True,
                                        rn_pairs=2,
                                        k_has_tail=False,
                                    ),
                                    hot_path=f"oMX-Q4X2 half4_tg Fused GU+Act rp=2 kl={kl_h4} Apple10 wide-K t0 zero-tail (fs-bddf)",
                                    min_gpu_generation="apple10",
                                    t_metal=tm,
                                    template_defs=tdefs_h4,
                                    buf_overrides=ov_h4,
                                    precision_contract=act_h4_contract,
                                )
    # fs-8f8g: oMX-XORT32 (hot xort3 + cold xort2 half4 + uniform xort3 + offload-none parity)
    # tg_simds=4, interleaved hot xort3, half4 cold sharing 4 KiB pal_tg[1024], dynamic R_tile=4/8
    for hf_x32, hc_opts in (("xort3_g128", (True, False)), ("none", (True,))):
        for has_cold in hc_opts:
            hc_lbl = "" if has_cold else "_hc0"
            l_opts = (12, 14, 16) if has_cold else (12,)
            for dtag_x, tm in (("bf16", "bfloat16_t"), ("f16", "half")):
                ov_x32 = {**base_ov, "x": f"const device {tm}*", "out": f"device {tm}*"}
                tdefs_x32 = {"T": tm, "ScalarT": "half"}
                if hf_x32 == "xort3_g128":
                    ov_x32["s_hot"] = "const device uint*"
                    ov_x32["pal3_dev"] = "const device half*"
                dtag_k = f"{dtag_x}_f16"
                for depth in l_opts:
                    if dtag_x == "f16" and depth != 12:
                        # High-register-pressure f16 m0 boundary coverage at L=14 and L=16
                        qmv_f16_cases = [(8, 1), (8, 4)] + ([(2, 4), (4, 4)] if depth == 16 else [])
                        for kl, ri in qmv_f16_cases:
                            ctx.capture_one(
                                f"omx_xort_qmv_x32f_L{depth}_{hf_x32}{hc_lbl}_kl{kl}_rn2_ri{ri}_m0_f16",
                                omx,
                                lambda depth=depth, hf_x32=hf_x32, has_cold=has_cold, kl=kl, ri=ri, dtag_k=dtag_k: (
                                    omx._get_omx_xort_qmv_kernel(
                                        mx,
                                        L=depth,
                                        hot_format=hf_x32,
                                        k_lanes=kl,
                                        rn=2,
                                        tg_simds=4,
                                        k_mod64=False,
                                        has_bias=True,
                                        dtype_tag=dtag_k,
                                        has_cold=has_cold,
                                        xort32_fast=True,
                                        r_iters=ri,
                                    )
                                ),
                                hot_path="oMX-XORT32 x32f QMV half4-cold R_tile (fs-8f8g)",
                                t_metal=tm,
                                template_defs=tdefs_x32,
                                buf_overrides=ov_x32,
                            )
                        fgu_f16_cases = [(8, 1), (8, 2)] + ([(2, 2), (4, 2)] if depth == 16 else [])
                        for kl, ri in fgu_f16_cases:
                            ctx.capture_one(
                                f"omx_xort_fgu_x32f_L{depth}_{hf_x32}{hc_lbl}_clamped_swiglu_kl{kl}_ri{ri}_m0_f16",
                                omx,
                                lambda depth=depth, hf_x32=hf_x32, has_cold=has_cold, kl=kl, ri=ri, dtag_k=dtag_k: (
                                    omx._get_omx_xort_fused_gu_act_kernel(
                                        mx,
                                        L=depth,
                                        hot_format=hf_x32,
                                        act="clamped_swiglu",
                                        gu_layout="split",
                                        k_lanes=kl,
                                        tg_simds=4,
                                        k_mod64=False,
                                        has_bias=True,
                                        dtype_tag=dtag_k,
                                        has_cold=has_cold,
                                        xort32_fast=True,
                                        r_iters=ri,
                                    )
                                ),
                                hot_path="oMX-XORT32 x32f Fused GU+Act half4-cold (fs-8f8g)",
                                t_metal=tm,
                                template_defs=tdefs_x32,
                                buf_overrides=ov_x32,
                                precision_contract=_ACT_SAFE_CONTRACTS,
                            )
                        continue
                    for kl in (2, 4, 8):
                        ri_opts = (1, 2, 4) if (depth == 12 or kl == 8) else (1, 4)
                        km_opts = (
                            (True, False)
                            if (
                                (dtag_x == "bf16" and (depth == 12 or kl == 8))
                                or (dtag_x == "f16" and kl == 8)
                            )
                            else (True,)
                        )
                        for ri in ri_opts:
                            for km in km_opts:
                                if dtag_x == "f16" and not km and ri != 4:
                                    continue
                                ctx.capture_one(
                                    f"omx_xort_qmv_x32f_L{depth}_{hf_x32}{hc_lbl}_kl{kl}_rn2_ri{ri}_m{int(km)}_{dtag_x}",
                                    omx,
                                    lambda depth=depth, hf_x32=hf_x32, has_cold=has_cold, kl=kl, ri=ri, km=km, dtag_k=dtag_k: (
                                        omx._get_omx_xort_qmv_kernel(
                                            mx,
                                            L=depth,
                                            hot_format=hf_x32,
                                            k_lanes=kl,
                                            rn=2,
                                            tg_simds=4,
                                            k_mod64=km,
                                            has_bias=True,
                                            dtype_tag=dtag_k,
                                            has_cold=has_cold,
                                            xort32_fast=True,
                                            r_iters=ri,
                                        )
                                    ),
                                    hot_path="oMX-XORT32 x32f QMV half4-cold R_tile (fs-8f8g)",
                                    t_metal=tm,
                                    template_defs=tdefs_x32,
                                    buf_overrides=ov_x32,
                                )
                    fgu_acts = ("clamped_swiglu", "swiglu", "geglu") if dtag_x == "bf16" else ("clamped_swiglu",)
                    for act in fgu_acts:
                        fgu_kls = (2, 4, 8) if (depth in (12, 16) and act == "clamped_swiglu" and dtag_x == "bf16") else (8,)
                        for kl in fgu_kls:
                            for ri in (1, 2):
                                km_opts = (
                                    (True, False)
                                    if (
                                        (dtag_x == "bf16" and (depth == 12 or act == "clamped_swiglu"))
                                        or (dtag_x == "f16" and ri == 2)
                                    )
                                    else (True,)
                                )
                                for km in km_opts:
                                    ctx.capture_one(
                                        f"omx_xort_fgu_x32f_L{depth}_{hf_x32}{hc_lbl}_{act}_kl{kl}_ri{ri}_m{int(km)}_{dtag_x}",
                                        omx,
                                        lambda depth=depth, hf_x32=hf_x32, has_cold=has_cold, act=act, kl=kl, ri=ri, km=km, dtag_k=dtag_k: (
                                            omx._get_omx_xort_fused_gu_act_kernel(
                                                mx,
                                                L=depth,
                                                hot_format=hf_x32,
                                                act=act,
                                                gu_layout="split",
                                                k_lanes=kl,
                                                tg_simds=4,
                                                k_mod64=km,
                                                has_bias=True,
                                                dtype_tag=dtag_k,
                                                has_cold=has_cold,
                                                xort32_fast=True,
                                                r_iters=ri,
                                            )
                                        ),
                                        hot_path="oMX-XORT32 x32f Fused GU+Act half4-cold (fs-8f8g)",
                                        t_metal=tm,
                                        template_defs=tdefs_x32,
                                        buf_overrides=ov_x32,
                                        precision_contract=_ACT_GEGLU_CONTRACTS if act == "geglu" else _ACT_SAFE_CONTRACTS,
                                    )
                    if dtag_x == "bf16" and depth == 12:
                        for ri in (1, 2):
                            ctx.capture_one(
                                f"omx_xort_fgu_x32f_L12_{hf_x32}{hc_lbl}_swiglu_interleaved_kl8_ri{ri}_m1_bf16",
                                omx,
                                lambda hf_x32=hf_x32, has_cold=has_cold, ri=ri: omx._get_omx_xort_fused_gu_act_kernel(
                                    mx,
                                    L=12,
                                    hot_format=hf_x32,
                                    act="swiglu",
                                    gu_layout="interleaved",
                                    k_lanes=8,
                                    tg_simds=4,
                                    k_mod64=True,
                                    has_bias=True,
                                    dtype_tag="bf16_f16",
                                    has_cold=has_cold,
                                    xort32_fast=True,
                                    r_iters=ri,
                                ),
                                hot_path="oMX-XORT32 x32f Fused GU+Act interleaved (fs-8f8g)",
                                t_metal=tm,
                                template_defs=tdefs_x32,
                                buf_overrides=ov_x32,
                                precision_contract=_ACT_SAFE_CONTRACTS,
                            )


def _collect_fast_shared_exact_linear_kernels(ctx: _CollectorCtx) -> None:
    from fast_shared import exact_linear_kernels as elk

    ov = {
        "x": "const device bfloat16_t*",
        "w": "const device uint*",
        "scales": "const device bfloat16_t*",
        "biases": "const device bfloat16_t*",
        "out": "device bfloat16_t*",
    }
    for bits, nr in ((4, 1), (4, 4), (4, 8), (8, 4), (8, 8)):
        ctx.capture_one(
            f"exact_qmv_b{bits}_r{nr}",
            elk,
            lambda bits=bits, nr=nr: elk._get_multi_row_qmv_kernel(nr, 2048, 2048, 64, bits, "qmv_fast"),
            hot_path="Exact B=1..8 Q4/Q8 QMV",
            t_metal="bfloat16_t",
            buf_overrides=ov,
        )
    for bits, nr in ((2, 8), (4, 8)):
        ctx.capture_one(
            f"exact_qmv_fast_stream_b{bits}_r{nr}",
            elk,
            lambda bits=bits, nr=nr: elk._get_multi_row_qmv_kernel(nr, 2048, 2048, 64, bits, "fast_stream"),
            hot_path="Exact B=8 Q2/Q4 production fast_stream QMV",
            t_metal="bfloat16_t",
            buf_overrides=ov,
        )
    for bits, nr in ((3, 4), (6, 4)):
        ctx.capture_one(
            f"exact_qmv356_b{bits}_r{nr}",
            elk,
            lambda bits=bits, nr=nr: elk._get_multi_row_qmv_356_kernel(nr, 64, bits, 8),
            hot_path="Exact 3/6-bit QMV",
            t_metal="bfloat16_t",
            buf_overrides=ov,
        )
    import mlx.core as mx  # noqa: PLC0415

    x_d = mx.zeros((1, 4, 256), dtype=mx.bfloat16, stream=mx.cpu)
    w_d = mx.zeros((256, 256), dtype=mx.bfloat16, stream=mx.cpu)
    ctx.capture_one(
        "exact_gemv_bf16_r4",
        elk,
        lambda: elk.try_multi_row_gemv_exact_bf16(x_d, w_d),
        hot_path="Exact multi-row BF16 GEMV",
        t_metal="bfloat16_t",
        buf_overrides={"w": "const device bfloat16_t*", "x": "const device bfloat16_t*", "out": "device bfloat16_t*"},
        stop_after=1,
    )


def _collect_fast_shared_argmax(ctx: _CollectorCtx) -> None:
    from fast_shared import argmax as am

    ctx.capture_one(
        "argmax_conf_stats_1pass",
        am,
        lambda: am._get_argmax_conf_kernel(),
        hot_path="1-pass argmax + confidence stats",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "V": "262144"},
        buf_overrides={"x": "const device bfloat16_t*", "out_idx": "device int*", "stats": "device float*"},
        precision_contract=("no_fp16_transcendental",),
    )
    ctx.capture_one(
        "argmax_nan",
        am,
        lambda: am._get_argmax_nan_kernel(),
        hot_path="NaN-safe argmax",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "V": "262144"},
        buf_overrides={"x": "const device bfloat16_t*", "out_idx": "device int*"},
    )
    for tag, mtype in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
        ctx.capture_one(
            f"argmax_conf_splitv_s1_{tag}",
            am,
            lambda: am._get_argmax_conf_splitv_s1_kernel(),
            hot_path="2-stage Split-V argmax + confidence stats S1 (fs-qy8z)",
            t_metal=mtype,
            template_defs={"T": mtype, "V": "248077"},
            buf_overrides={
                "x": f"const device {mtype}*",
                "part_idx": "device int*",
                "part_stats": "device float*",
            },
            precision_contract=("no_fp16_transcendental",),
        )
        ctx.capture_one(
            f"argmax_nan_splitv_s1_{tag}",
            am,
            lambda: am._get_argmax_nan_splitv_s1_kernel(),
            hot_path="2-stage Split-V NaN-safe argmax S1 (fs-qy8z)",
            t_metal=mtype,
            template_defs={"T": mtype, "V": "248077"},
            buf_overrides={
                "x": f"const device {mtype}*",
                "part_idx": "device int*",
                "part_val": "device float*",
            },
        )
    ctx.capture_one(
        "argmax_conf_splitv_s2",
        am,
        lambda: am._get_argmax_conf_splitv_s2_kernel(),
        hot_path="2-stage Split-V argmax + confidence stats S2 (fs-qy8z)",
        t_metal="float",
        buf_overrides={
            "part_idx": "const device int*",
            "part_stats": "const device float*",
            "out_idx": "device int*",
            "stats": "device float*",
        },
        precision_contract=("no_fp16_transcendental",),
    )
    ctx.capture_one(
        "argmax_nan_splitv_s2",
        am,
        lambda: am._get_argmax_nan_splitv_s2_kernel(),
        hot_path="2-stage Split-V NaN-safe argmax S2 (fs-qy8z)",
        t_metal="float",
        buf_overrides={
            "part_idx": "const device int*",
            "part_val": "const device float*",
            "out_idx": "device int*",
        },
    )


def _collect_fast_shared_chunked_head(ctx: _CollectorCtx) -> None:
    from fast_shared import chunked_head as ch

    barron_contract = ("strict_ieee",)
    for tag, mtype in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
        is_fp16 = "1" if tag == "f16" else "0"
        for use_cap in (0, 1):
            cap_tag = "cap" if use_cap else "raw"
            ctx.capture_one(
                f"barron_ce_{tag}_{cap_tag}",
                ch,
                lambda: ch._get_barron_ce_metal_kernel(),
                hot_path="Fused 2-pass streaming Barron Eq. (6) chunked CE (fs-lell)",
                t_metal=mtype,
                template_defs={"T": mtype, "USE_CAP": str(use_cap), "IS_FP16": is_fp16},
                buf_overrides={
                    "z_in": f"const device {mtype}*",
                    "targets": "const device int*",
                    "sc_in": "const device float*",
                    "cfg": "const device float*",
                    "dz_pos": f"device {mtype}*",
                    "loss_out": "device float*",
                    "neg_out": "device float*",
                    "row_scale_out": "device float*",
                },
                precision_contract=barron_contract,
            )
            ctx.capture_one(
                f"barron_fkl_dense_{tag}_{cap_tag}",
                ch,
                lambda: ch._get_barron_fkl_dense_metal_kernel(),
                hot_path="Fused streaming Barron Eq. (5)+(9) Bregman Forward KL (fs-lell)",
                t_metal=mtype,
                template_defs={"T_X": mtype, "T_Y": mtype, "USE_CAP": str(use_cap), "IS_FP16": is_fp16},
                buf_overrides={
                    "zs_in": f"const device {mtype}*",
                    "zt_in": f"const device {mtype}*",
                    "sc_in": "const device float*",
                    "cfg": "const device float*",
                    "dz_out": f"device {mtype}*",
                    "loss_out": "device float*",
                    "row_scale_out": "device float*",
                },
                precision_contract=barron_contract,
            )
    # Mixed student/teacher dtype instantiations (e.g., BF16/FP16 student vs FP32/BF16 teacher_logits)
    mixed_pairs = (
        ("bf16", "bfloat16_t", "f32", "float", "0", 1),
        ("bf16", "bfloat16_t", "f32", "float", "0", 0),
        ("f16", "half", "f32", "float", "1", 1),
        ("f16", "half", "f32", "float", "1", 0),
        ("f32", "float", "bf16", "bfloat16_t", "0", 1),
        ("f16", "half", "bf16", "bfloat16_t", "1", 1),
    )
    for x_tag, x_mtype, y_tag, y_mtype, is_fp16, use_cap in mixed_pairs:
        cap_tag = "cap" if use_cap else "raw"
        ctx.capture_one(
            f"barron_fkl_dense_{x_tag}_{y_tag}_{cap_tag}",
            ch,
            lambda: ch._get_barron_fkl_dense_metal_kernel(),
            hot_path=f"Fused streaming Barron Eq. (5)+(9) mixed {x_tag}/{y_tag} Forward KL (fs-lell)",
            t_metal=x_mtype,
            template_defs={"T_X": x_mtype, "T_Y": y_mtype, "USE_CAP": str(use_cap), "IS_FP16": is_fp16},
            buf_overrides={
                "zs_in": f"const device {x_mtype}*",
                "zt_in": f"const device {y_mtype}*",
                "sc_in": "const device float*",
                "cfg": "const device float*",
                "dz_out": f"device {x_mtype}*",
                "loss_out": "device float*",
                "row_scale_out": "device float*",
            },
            precision_contract=barron_contract,
        )


def _collect_fast_shared_kv_ood_gate(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import kv_ood_gate as kog

    for tag, mtype in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
        ctx.capture_one(
            f"eta_range_d256_g64_{tag}",
            kog,
            lambda: kog._get_metal_eta_range_kernel(mx),
            hot_path="Policy Q4C post-Hadamard group-64 eta_range OOD gate (fs-r4bs)",
            t_metal=mtype,
            template_defs={"T": mtype},
            buf_overrides={
                "x_rot": f"const device {mtype}*",
                "c_rot": f"const device {mtype}*",
                "params": "const device uint*",
                "stats": "device float*",
            },
            precision_contract=("no_fp16_transcendental",),
        )


def _collect_fast_shared_rope_q064(ctx: _CollectorCtx) -> None:
    from fast_shared import rope_q064 as rq

    for per_freq in (False, True):
        mode_tag = "perfreq" if per_freq else "bcast"
        for use_u64 in (False, True):
            idx_tag = "u64" if use_u64 else "i32"
            pos_ptr = "const device ulong*" if use_u64 else "const device int*"
            for tag, mtype in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
                ctx.capture_one(
                    f"rope_q064_cos_sin_{mode_tag}_{idx_tag}_{tag}",
                    rq,
                    lambda pf=per_freq, u64=use_u64: rq._cos_sin_metal_kernel(pf, u64),
                    hot_path="Zero-SFU pure-32b Horner Q0.64 quadrant-folded RoPE (fs-dzjf)",
                    t_metal=mtype,
                    template_defs={"ACT": mtype},
                    buf_overrides={
                        "pos_flat": pos_ptr,
                        "w_u32": "const device uint*",
                        "c_out": f"device {mtype}*",
                        "s_out": f"device {mtype}*",
                    },
                    precision_contract=("no_fast_fmax", "no_fp16_transcendental"),
                )
def _collect_fast_shared_kv_quant(ctx: _CollectorCtx) -> None:
    from fast_shared import kv_quant as kvq

    ctx.capture_many(
        kvq,
        lambda: kvq._get_metal_fwht64_kernels(),
        hot_path="KV QuaRot FWHT-64 SIMD",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            "inp": "const device bfloat16_t*",
            "signs": "const device int8_t*",
            "params": "const device uint*",
            "out": "device bfloat16_t*",
        },
    )


def _collect_fast_shared_splitzip(ctx: _CollectorCtx) -> None:
    from fast_shared import splitzip as sz

    pack_bufs = {
        "x64": "const device uint64_t*",
        "dict15": "const device uint8_t*",
        "lo32": "device uint32_t*",
        "nib16": "device uint16_t*",
        "esc": "device uint32_t*",
        "meta": "device uint32_t*",
    }
    unpack_bufs = {
        "lo32": "const device uint32_t*",
        "nib16": "const device uint16_t*",
        "esc": "const device uint32_t*",
        "meta": "const device uint32_t*",
        "dict15": "const device uint8_t*",
        "raw64": "const device uint64_t*",
        "out": "device uint16_t*",
    }
    for cap in sz.ESC_CAPS:  # the escape cap is a template constant; audit both shipped instantiations
        ctx.capture_many(
            sz,
            lambda: sz._get_splitzip_kernels(),
            prefix=f"c{cap}_",
            hot_path="SplitZip-Top15 L1 prefix-cache BF16 pack/unpack",
            template_defs={"C": str(cap)},
            per_name_overrides={
                "fast_shared_splitzip_pack": {"buf_overrides": pack_bufs},
                "fast_shared_splitzip_unpack": {"buf_overrides": unpack_bufs},
            },
        )


def _collect_fast_shared_metal_mpp(ctx: _CollectorCtx) -> None:
    from fast_shared import metal_mpp as mpp

    for ep in ("none", "bias", "bias_gelu"):
        ctx.capture_one(
            f"mpp_matmul_64x64_{ep}",
            mpp,
            lambda ep=ep: mpp.make_mpp_matmul_kernel(f"fs_mpp_mm_{ep}", epilogue=ep, tm=64, tn=64, sgs=4),
            hot_path="Metal 4 MPP FP16 matmul",
            t_metal="half",
            buf_overrides={
                "A": "const device half*",
                "B": "const device half*",
                "Bias": "const device half*",
                "C": "device half*",
            },
            requires_metal4=True,
        )


def _collect_fast_shared_metal_mpp_bf16(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import metal_mpp_bf16 as mppb

    ctx.capture_one(
        "mpp_bf16_linear_32x32",
        mppb,
        lambda: mppb.make_mpp_bf16_linear_kernel(32, 32),
        hot_path="Metal 4 MPP BF16 linear",
        t_metal="bfloat",
        buf_overrides={"A": "const device bfloat*", "B": "const device bfloat*", "C": "device bfloat*"},
        requires_metal4=True,
    )
    ctx.capture_one(
        "mpp_bf16_linear_64x64_swap2d",
        mppb,
        lambda: mppb.make_mpp_bf16_linear_kernel(64, 64, swap_2d=True),
        hot_path="Metal 4 MPP BF16 linear (Apple10 2D axis swap)",
        t_metal="bfloat",
        buf_overrides={"A": "const device bfloat*", "B": "const device bfloat*", "C": "device bfloat*"},
        requires_metal4=True,
    )
    geglu_ov = {
        "A": "const device bfloat*",
        "Wg": "const device bfloat*",
        "Wu": "const device bfloat*",
        "Out": "device bfloat*",
    }
    ctx.capture_one(
        "mpp_bf16_geglu_64x32",
        mppb,
        lambda: mppb.make_mpp_bf16_geglu_kernel(64, 32),
        hot_path="Metal 4 MPP BF16 fused GeGLU",
        t_metal="bfloat",
        buf_overrides=geglu_ov,
        requires_metal4=True,
    )
    ctx.capture_one(
        "mpp_bf16_geglu_64x32_swap2d",
        mppb,
        lambda: mppb.make_mpp_bf16_geglu_kernel(64, 32, swap_2d=True),
        hot_path="Metal 4 MPP BF16 fused GeGLU (Apple10 2D axis swap)",
        t_metal="bfloat",
        buf_overrides=geglu_ov,
        requires_metal4=True,
    )
    ctx.capture_one(
        "mpp_bf16_geglu_64x64",
        mppb,
        lambda: mppb.make_mpp_bf16_geglu_kernel(64, 64),
        hot_path="Metal 4 MPP BF16 fused GeGLU (Apple10 64x64)",
        t_metal="bfloat",
        buf_overrides=geglu_ov,
        requires_metal4=True,
    )
    # Build-and-launch fused_geglu_split captured via _CaptureStop on kernel call (zero GPU dispatch!)
    dummy = mx.zeros((1, 16), dtype=mx.bfloat16, stream=mx.cpu)
    ctx.capture_one(
        "fused_geglu_split_bf16",
        mppb,
        lambda: mppb.fused_geglu_split(dummy),
        hot_path="Fused GeGLU split",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={"gate_up": "const device bfloat16_t*", "out": "device bfloat16_t*"},
        stop_after=1,
    )


def _collect_fast_shared_metal_mpp_int8(ctx: _CollectorCtx) -> None:
    from fast_shared import metal_mpp_int8 as mppi

    gemm_ov = {
        "x_q": "const device int8_t*",
        "x_meta": "const device uint*",
        "wq": "const device uint*",
        "w_i8": "const device int8_t*",
        "w_i4": "const device uint*",
        "w_meta": "const device uint*",
        "bias": "const device bfloat*",
        "out": "device bfloat*",
    }

    ctx.capture_one(
        "mpp_qx_i8_k64_bf16_2048",
        mppi,
        lambda: mppi._get_qx_kernel(2048, "bf16"),
        hot_path="W8A8 activation INT8 quantizer",
        t_metal="bfloat16_t",
        buf_overrides={"x": "const device bfloat16_t*", "x_q": "device int8_t*", "x_meta": "device uint*"},
    )
    ctx.capture_one(
        "mpp_int8_gemm_w8_inline_bf16",
        mppi,
        lambda: mppi._get_gemm_kernel(
            bits=8, k=2048, n=4096, tm=64, tn=64, sgs=4, has_bias=False, out_dtype_name="bf16", inline_weight_unpack=True
        ),
        hot_path="Apple10 NAX W8A8 inline unpack GEMM",
        t_metal="bfloat",
        buf_overrides=gemm_ov,
        min_gpu_generation="apple10",
        requires_metal4=True,
    )
    ctx.capture_one(
        "mpp_int8_gemm_w8_inline_bf16_b16",
        mppi,
        lambda: mppi._get_gemm_kernel(
            bits=8,
            k=4096,
            n=12288,
            tm=64,
            tn=64,
            sgs=4,
            has_bias=False,
            out_dtype_name="bf16",
            inline_weight_unpack=True,
            use_band16=True,
        ),
        hot_path="Apple10 NAX W8A8 inline unpack GEMM (band16 gated m_tiles>16)",
        t_metal="bfloat",
        buf_overrides=gemm_ov,
        min_gpu_generation="apple10",
        requires_metal4=True,
    )
    for label, hot, kw in (
        (
            "mpp_int8_gemm_w8_packed_64x128_bf16",
            "Apple10 NAX W8A8 packed 64x128 sg8 GEMM",
            dict(bits=8, k=4096, n=8192, tm=64, tn=128, sgs=8, has_bias=False, out_dtype_name="bf16", inline_weight_unpack=False, use_band16=False),
        ),
        (
            "mpp_int8_gemm_w8_packed_64x128_bf16_bias",
            "Apple10 NAX W8A8 packed 64x128 sg8 GEMM (+bias)",
            dict(bits=8, k=4096, n=8192, tm=64, tn=128, sgs=8, has_bias=True, out_dtype_name="bf16", inline_weight_unpack=False, use_band16=False),
        ),
        (
            "mpp_int8_gemm_w4_packed_64x128_bf16",
            "Apple10 NAX W4A8 packed 64x128 sg8 GEMM",
            dict(bits=4, k=4096, n=8192, tm=64, tn=128, sgs=8, has_bias=False, out_dtype_name="bf16", inline_weight_unpack=False, use_band16=False),
        ),
        (
            "mpp_int8_gemm_w4_packed_64x128_bf16_b16",
            "Apple10 NAX W4A8 packed 64x128 sg8 GEMM (band8)",
            dict(bits=4, k=5376, n=16384, tm=64, tn=128, sgs=8, has_bias=False, out_dtype_name="bf16", inline_weight_unpack=False, use_band16=True),
        ),
        (
            "mpp_int8_gemm_w8_inline_64x128_bf16",
            "Apple10 NAX W8A8 inline 64x128 sg8 GEMM",
            dict(bits=8, k=4096, n=8192, tm=64, tn=128, sgs=8, has_bias=False, out_dtype_name="bf16", inline_weight_unpack=True, use_band16=False),
        ),
        (
            "mpp_int8_gemm_w8_inline_64x128_bf16_b16",
            "Apple10 NAX W8A8 inline 64x128 sg8 GEMM (band8)",
            dict(bits=8, k=4096, n=12288, tm=64, tn=128, sgs=8, has_bias=False, out_dtype_name="bf16", inline_weight_unpack=True, use_band16=True),
        ),
        (
            "mpp_int8_gemm_w8_inline_64x128_bf16_bias",
            "Apple10 NAX W8A8 inline 64x128 sg8 GEMM (+bias)",
            dict(bits=8, k=4096, n=8192, tm=64, tn=128, sgs=8, has_bias=True, out_dtype_name="bf16", inline_weight_unpack=True, use_band16=False),
        ),
        (
            "mpp_int8_gemm_w4_inline_64x128_bf16",
            "Apple10 NAX W4A8 inline 64x128 sg8 GEMM",
            dict(bits=4, k=4096, n=8192, tm=64, tn=128, sgs=8, has_bias=False, out_dtype_name="bf16", inline_weight_unpack=True, use_band16=False),
        ),
        (
            "mpp_int8_gemm_w4_inline_64x128_bf16_b16",
            "Apple10 NAX W4A8 inline 64x128 sg8 GEMM (band8)",
            dict(bits=4, k=5376, n=16384, tm=64, tn=128, sgs=8, has_bias=False, out_dtype_name="bf16", inline_weight_unpack=True, use_band16=True),
        ),
    ):
        ctx.capture_one(
            label,
            mppi,
            lambda _kw=kw: mppi._get_gemm_kernel(**_kw),
            hot_path=hot,
            t_metal="bfloat",
            buf_overrides=gemm_ov,
            min_gpu_generation="apple10",
            requires_metal4=True,
        )


def _collect_fast_shared_qsa_indexer_32b(ctx: _CollectorCtx) -> None:
    from fast_shared import qsa_indexer_32b as qi

    qi_ov = {
        "Q": "const device bfloat16_t*",
        "K": "const device bfloat16_t*",
        "mu": "const device float*",
        "e0": "const device float*",
        "s_head": "const device float*",
        "r_haar_f16": "const device half*",
        "r_eff_f16": "const device half*",
        "r_base_pad_f16": "const device half*",
        "c_pre": "const device float*",
        "mu_slots": "const device float*",
        "e0_slots": "const device float*",
        "s_head_slots": "const device float*",
        "c_pre_slots": "const device float*",
        "jensen_scale": "const device float*",
        "keys_u64": "const device ulong*",
        "blk_indices": "const device int*",
        "complete_per_t": "const device int*",
        "complete_b_t": "const device int*",
        "slot_ids": "const device uint*",
        "slice_cfg": "const device int*",
        "blk_scores": "device float*",
        "scores": "device float*",
        "out_keys": "device ulong*",
        "out_u64": "device ulong*",
        "q_prep": "device float*",
        "q_in": "const device float*",
    }
    for kt in (2, 4):
        ctx.capture_one(
            f"qsa_idx_rb2_112_kt{kt}",
            qi,
            lambda kt=kt: qi._build_single_launch_indexer_rb2_112_kernel(k_tile=kt, jensen_mode="linear"),
            hot_path="QSA 32B indexer score",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=qi_ov,
        )
    ctx.capture_one(
        "qsa_idx_composed_kt4",
        qi,
        lambda: qi._build_single_launch_indexer_composed_kernel(k_tile=4),
        hot_path="QSA composed 32B indexer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=qi_ov,
    )
    ctx.capture_one(
        "qsa_encode_blocks_rb2_112",
        qi,
        lambda: qi._build_encode_blocks_rb2_112_kernel(),
        hot_path="QSA 32B block encoder",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=qi_ov,
    )
    ctx.capture_one(
        "qsa_encode_blocks_composed_defl128_batched",
        qi,
        lambda: qi._build_encode_blocks_composed_defl128_batched_kernel(),
        hot_path="QSA 32B composed defl128 batched block encoder (fs-q28x)",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=qi_ov,
    )
    ctx.capture_one(
        "qsa_idx_rb2_112_q_prep",
        qi,
        lambda: qi._build_rb2_112_q_prep_kernel(),
        hot_path="QSA 32B query prep",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **qi_ov,
            "q_planes": "device ulong*",
            "q_meta": "device float*",
        },
    )
    ctx.capture_one(
        "qsa_idx_composed_q_prep",
        qi,
        lambda: qi._build_composed_q_prep_kernel(),
        hot_path="QSA 32B composed query prep (fs-q28x)",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **qi_ov,
            "q_planes": "device ulong*",
            "q_meta": "device float*",
            "q_ab": "device float*",
        },
    )
    ctx.capture_one(
        "qsa_idx_rb2_112_score_qt4",
        qi,
        lambda: qi._build_rb2_112_score_qt4_kernel(k_tile=4),
        hot_path="QSA 32B qt4 scorer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **qi_ov,
            "q_planes": "const device ulong*",
            "q_meta": "const device float*",
        },
    )
    ctx.capture_one(
        "qsa_idx_composed_score_qt4_kt2",
        qi,
        lambda: qi._build_composed_score_qt4_kernel(k_tile=2),
        hot_path="QSA 32B composed qt4 kt2 scorer (fs-q28x)",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **qi_ov,
            "q_planes": "const device ulong*",
            "q_meta": "const device float*",
            "q_ab": "const device float*",
        },
    )
    for kt in (2, 4):
        ctx.capture_one(
            f"qsa_idx_rb2_112_persist_kt{kt}",
            qi,
            lambda kt=kt: qi._build_persistent_indexer_rb2_112_kernel(k_tile=kt, jensen_mode="linear"),
            hot_path="QSA 32B persistent-SM RB2-112 scorer (fs-q28x)",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=qi_ov,
        )
        ctx.capture_one(
            f"qsa_idx_composed_persist_kt{kt}",
            qi,
            lambda kt=kt: qi._build_persistent_indexer_composed_kernel(k_tile=kt),
            hot_path="QSA 32B persistent-SM composed scorer (fs-q28x)",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=qi_ov,
        )
    ctx.capture_one(
        "qsa_idx_composed_score_qt1",
        qi,
        lambda: qi._build_composed_score_qt1_kernel(),
        hot_path="QSA 32B composed qt1 scorer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **qi_ov,
            "q_planes": "const device ulong*",
            "q_meta": "const device float*",
            "q_ab": "const device float*",
        },
    )
    ctx.capture_one(
        "qsa_idx_rb2_112_score_qt1",
        qi,
        lambda: qi._build_rb2_112_score_qt1_kernel(),
        hot_path="QSA 32B RB2-112 qt1 scorer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **qi_ov,
            "q_planes": "const device ulong*",
            "q_meta": "const device float*",
        },
    )
    ctx.capture_one(
        "qsa_encode_blocks_composed_defl128",
        qi,
        lambda: qi._build_encode_blocks_composed_defl128_kernel(),
        hot_path="QSA 32B composed defl128 block encoder",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=qi_ov,
    )
    ctx.capture_one(
        "qsa_encode_blocks_rb2_112_batched",
        qi,
        lambda: qi._build_encode_blocks_rb2_112_batched_kernel(),
        hot_path="QSA 32B RB2-112 batched block encoder",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=qi_ov,
    )
    ctx.capture_one(
        "qsa_idx_rb2_112_batched_kt2",
        qi,
        lambda: qi._build_single_launch_indexer_rb2_112_batched_kernel(),
        hot_path="QSA 32B single-launch RB2-112 batched scorer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=qi_ov,
    )


def _collect_fast_shared_roofline(ctx: _CollectorCtx) -> None:
    from fast_shared import roofline as rf

    ctx.capture_one(
        "probe_mpp_64x64_fp16",
        rf,
        lambda: rf._build_mpp_64x64("float16"),
        hot_path="Roofline MPP 64x64 probe",
        is_hot_path=False,
        t_metal="half",
        buf_overrides={"A": "const device half*", "B": "const device half*", "Dims": "const device uint*", "C": "device half*"},
        requires_metal4=True,
    )
    ctx.capture_one(
        "probe_mpp_64x64_bf16",
        rf,
        lambda: rf._build_mpp_64x64("bfloat16"),
        hot_path="Roofline MPP 64x64 BF16 probe",
        is_hot_path=False,
        t_metal="bfloat",
        buf_overrides={"A": "const device bfloat*", "B": "const device bfloat*", "Dims": "const device uint*", "C": "device bfloat*"},
        requires_metal4=True,
    )
    ctx.capture_many(
        rf,
        lambda: rf.measure_dram_bw([], dvfs_prewarm_ms=0.0, collect_agx_telemetry=False),
        hot_path="Roofline DRAM bandwidth probes (offline)",
        is_hot_path=False,
        t_metal="uint",
        buf_overrides={"src": "const device uint*", "dst": "device uint*"},
    )
    for pipe_name in sorted(rf.AGX_PIPE_PROBE_SOURCES.keys()):
        ctx.capture_one(
            f"probe_agx_pipe_{pipe_name}",
            rf,
            lambda pipe_name=pipe_name: rf._build_agx_pipe_kernel(pipe_name),
            hot_path=f"Roofline AGX 5-pipe probe ({pipe_name}, fs-cu00)",
            is_hot_path=False,
            t_metal="float",
            buf_overrides={
                "seed": "const device uint*",
                "params": "const device uint*",
                "fparams": "const device float*",
                "out": "device float*",
            },
        )


def _collect_fast_search_vpack(ctx: _CollectorCtx) -> None:
    from fast_search import vpack as vp

    vp_ov = {
        "q": "const device float*",
        "q_f16": "const device half*",
        "q_packed": "const device uint*",
        "q_scales": "const device float*",
        "q_center": "const device float*",
        "signs": "const device int8_t*",
        "codes": "const device uint*",
        "codes_u8": "const device uchar*",
        "scales": "const device half*",
        "biases": "const device half*",
        "meta": "const device uint*",
        "lut": "const device float*",
        "lut_f16": "const device half*",
        "cb": "const device float*",
        "x": "const device float*",
        "w": "const device float*",
        "scores": "device float*",
        "out": "device float*",
        "out_codes": "device uint*",
        "out_meta": "device uint*",
        "params": "const device uint*",
        "fparams": "const device float*",
        "docs": "const device half*",
        "doc_offsets": "const device int*",
        "cand_ids": "const device int*",
    }
    for dim in range(128, 2049, 128):
        for output in ("rotate", "signs"):
            ctx.capture_one(
                f"vpack_q_fwht_{output}_d{dim}",
                vp,
                lambda dim=dim, output=output: vp._build_q_center_fwht_pack_kernel(dim, output=output),
                hot_path="vpack query preparation",
                t_metal="float",
                buf_overrides={**vp_ov, "q_bits": "device uint*"},
            )
    ctx.capture_one(
        "vpack_q_fwht_pack_d512",
        vp,
        lambda: vp._build_q_center_fwht_pack_kernel(512),
        hot_path="vpack query FWHT pack",
        t_metal="float",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_gw1b_dense_d512",
        vp,
        lambda: vp._build_gw1b_dense_kernel(512, 16),
        hot_path="vpack GW1B dense search",
        t_metal="float",
        buf_overrides={
            **vp_ov,
            "q_bits": "const device uint*",
            "d_bits": "const device uint*",
            "q_norm": "const device float*",
            "q_const": "const device float*",
            "d_norms": "const device half*",
        },
    )
    ctx.capture_one(
        "vpack_pq4d_c16_dense_d512",
        vp,
        lambda: vp._build_pq4d_c16_dense_kernel(512, 16, False),
        hot_path="vpack PQ4D dense search",
        t_metal="float",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_e8_2b_dense_d512",
        vp,
        lambda: vp._build_e8_2b_dense_kernel(512, True, 16),
        hot_path="vpack E8-2b dense search",
        t_metal="float",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_l5_r4_dense_d512",
        vp,
        lambda: vp._build_l5_r4_dense_kernel(512, True, 16, "none"),
        hot_path="vpack L5-R4 dense search",
        t_metal="float",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_fp16_dense_rerank_d512",
        vp,
        lambda: vp._build_fp16_dense_rerank_batch_kernel(512),
        hot_path="vpack FP16 dense rerank",
        t_metal="half",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_packed10_dense_rerank_d1024",
        vp._vpack_packed10,
        lambda: vp._vpack_packed10._metal_kernel(1024),
        hot_path="vpack packed10 dense rerank",
        t_metal="float",
        buf_overrides={
            "q": "const device half*", "ids": "const device uint*", "high": "const device char*",
            "low": "const device uchar*", "scales": "const device half*", "scores": "device float*",
        },
    )
    from fast_search.codecs import e8 as codec_e8
    from fast_search.codecs import e8_metal as fused_e8
    from fast_search.codecs import grouped9
    from fast_search.codecs import gw1b as codec_gw1b
    from fast_search.codecs import l5 as codec_l5
    from fast_search.codecs import pq4d as codec_pq4d

    for exact in (False, True):
        inputs = {"exponent": "const device float*"} if exact else {
            "src": "const device float*", "norms": "const device float*", "flags": "device uint*",
        }
        for dim in (128, 384, 512, 768, 1024):
            lbl = fused_e8.kernel_spec(dim, exact=exact)["name"]
            ctx.capture_one(
                lbl,
                fused_e8,
                lambda dim=dim, exact=exact: fused_e8._kernel(dim, exact),
                hot_path="vpack E8 fused index build (offline)",
                is_hot_path=False,
                t_metal="float",
                buf_overrides={
                    **inputs, "xn": "const device float*", "alphas": "const device float*",
                    "codes": "device uint*", "selected": "device half*",
                },
            )

    codec_ov = {
        **vp_ov,
        "q_c_rot": "const device half*",
        "q_rot": "const device float*",
        "q_planes": "const device uint*",
        "q_delta": "const device float*",
        "q_bits": "const device uint*",
        "q_norm": "const device float*",
        "d_bits": "const device uint*",
        "d_norms": "const device half*",
        "scale_bias": "const device half*",
        "codebook": "const device float*",
        "T": "const device float*",
        "cfg": "const device uint*",
        "q_toks_param": "const device uint*",
        "x_in": "const device float*",
        "inv_rms": "const device float*",
        "w0_in": "const device uint*",
        "w1_in": "const device uint*",
        "w2_in": "const device uint*",
        "stats_in": "const device float*",
        "w0_a": "const device uint*",
        "w1_a": "const device uint*",
        "w2_a": "const device uint*",
        "stats_a": "const device float*",
        "w0_b": "const device uint*",
        "w1_b": "const device uint*",
        "w2_b": "const device uint*",
        "stats_b": "const device float*",
        "partial_in": "const device float*",
        "partial_out": "device float*",
        "doc_scores": "device float*",
        "out_f16": "device half*",
        "out_keys": "device ulong*",
        "out_scores": "device float*",
        "out_ids": "device uint*",
        "out_w0": "device uint*",
        "out_w1": "device uint*",
        "out_w2": "device uint*",
        "out_stats": "device float*",
        "codes_out": "device uint*",
        "sb_out": "device half*",
    }
    ctx.capture_one(
        "vpack_e8_2b_dense_qt4_d512",
        codec_e8,
        lambda: codec_e8._build_e8_2b_dense_qtiled_kernel(512, True, 4, 16),
        hot_path="vpack E8-2b Q-tiled dense search",
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_gw1b_4bq_dense_fused_topk_d512",
        codec_gw1b,
        lambda: codec_gw1b._build_gw1b_4bq_dense_fused_topk_kernel(512, 2, True),
        hot_path="vpack GW1B 4-bit query fused TopK dense search",
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_gw1b_4bq_dense_d512",
        codec_gw1b,
        lambda: codec_gw1b._build_gw1b_4bq_dense_kernel(512, 16),
        hot_path="vpack GW1B 4-bit query dense search",
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_gw1b_4bq_dense_qt4_d512",
        codec_gw1b,
        lambda: codec_gw1b._build_gw1b_4bq_dense_qtiled_kernel(512, 4, 16),
        hot_path="vpack GW1B 4-bit query Q-tiled dense search",
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_gw1b_dense_qt8_d512",
        codec_gw1b,
        lambda: codec_gw1b._build_gw1b_dense_qtiled_kernel(512, 8, 16),
        hot_path="vpack GW1B 1-bit query Q-tiled dense search",
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_gw1b_maxsim_d512",
        codec_gw1b,
        lambda: codec_gw1b._build_gw1b_maxsim_kernel(512, agg_max=True),
        hot_path="vpack GW1B single-query MaxSim",
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_gw1b_quantize_q4_planes_d512",
        codec_gw1b,
        lambda: codec_gw1b._build_quantize_query_4bit_planes_kernel(512),
        hot_path="vpack GW1B 4-bit query plane quantizer",
        t_metal="float",
        buf_overrides={**codec_ov, "q_planes": "device uint*", "q_delta": "device float*"},
    )
    ctx.capture_one(
        "vpack_l5_r4_block_encoder",
        codec_l5,
        lambda: codec_l5._build_l5_r4_block_encoder_kernel(4, 2),
        hot_path="vpack L5-R4 offline block encoder",
        is_hot_path=False,
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_l5_r4_warped_block_encoder",
        codec_l5,
        lambda: codec_l5._build_l5_r4_warped_block_encoder_kernel(4, 2),
        hot_path="vpack L5-R4 offline warped block encoder",
        is_hot_path=False,
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_l5_r4_pack_finalize_d512",
        codec_l5,
        lambda: codec_l5._build_l5_r4_pack_finalize_kernel(512),
        hot_path="vpack L5-R4 offline pack finalize",
        is_hot_path=False,
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_l5_r4_dual_pack_finalize_d512",
        codec_l5,
        lambda: codec_l5._build_l5_r4_dual_pack_finalize_kernel(512, "dg_55_75"),
        hot_path="vpack L5-R4 offline dual-grid pack finalize",
        is_hot_path=False,
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_many(
        codec_l5,
        lambda: codec_l5._build_l5_r4_dense_qtiled_kernel(512, True, "none"),
        prefix="vpack_l5_r4_qtiled_",
        hot_path="vpack L5-R4 Q-tiled dense search",
        t_metal="float",
        buf_overrides={**codec_ov, "q_c_rot": "const device float*"},
    )
    ctx.capture_one(
        "vpack_pq4d_c16_dense_qt2_d512",
        codec_pq4d,
        lambda: codec_pq4d._build_pq4d_c16_dense_qtiled_kernel(512, 2, True, 16, False),
        hot_path="vpack PQ4D Q-tiled dense search",
        t_metal="float",
        buf_overrides=codec_ov,
    )
    ctx.capture_one(
        "vpack_pq4d_dequant_f16_d512",
        codec_pq4d,
        lambda: codec_pq4d._build_pq4d_dequant_f16_kernel(512),
        hot_path="vpack PQ4D FP16 dequantizer",
        t_metal="float",
        buf_overrides=codec_ov,
    )

    ctx.capture_one(
        "vpack_grouped9_dense_rerank_d1024",
        grouped9,
        lambda: grouped9.metal_kernel(1024),
        hot_path="vpack grouped9 dense rerank",
        t_metal="float",
        buf_overrides={
            "q": "const device half*", "ids": "const device uint*", "high": "const device char*",
            "low": "const device uchar*", "scales": "const device half*", "scores": "device float*",
        },
    )
    ctx.capture_one(
        "gw1b_maxsim_batch_u4_max",
        vp,
        lambda: vp._build_gw1b_maxsim_batch_kernel(512, agg_max=True),
        hot_path="vpack GW1B batched MaxSim agg=max (fs-r3b0)",
        t_metal="float",
        buf_overrides={
            **vp_ov,
            "q_bits": "const device uint*",
            "q_norm": "const device float*",
            "q_const": "const device float*",
            "d_bits": "const device uint*",
            "d_norms": "const device half*",
            "doc_offsets": "const device int*",
            "q_toks_param": "const device uint*",
            "doc_scores": "device float*",
        },
    )
    for _tg, _m in ((32, 2), (128, 4), (256, 4), (128, 0)):
        for _drop, _signed, _pos, _s1, _oi64, _id_t in (
            (True, False, False, False, True, "uint"),
            (True, False, False, True, True, "uint"),
            (False, True, False, False, False, "int"),
            (False, False, False, False, False, "uint"),
            (False, False, True, False, False, None),
        ):
            _fk_ov = {
                "scores": "const device float*",
                "out_ids": "device long*" if _oi64 else "device uint*",
                "out_scores": "device float*",
            }
            if _id_t is not None:
                _fk_ov["ids"] = f"const device {_id_t}*"
            _k_val = 16 if _s1 else 10
            ctx.capture_one(
                f"vpack_final_topk_k{_k_val}_tg{_tg}_m{_m}_d{int(_drop)}_s{int(_signed)}_p{int(_pos)}_s1{int(_s1)}_i64{int(_oi64)}",
                vp,
                lambda kv=_k_val, tg=_tg, m=_m, dr=_drop, sg=_signed, ps=_pos, s1=_s1, o64=_oi64: vp._build_final_topk_kernel(
                    kv, tg, m, drop_invalid=dr, signed_ids=sg, pos_ids=ps, stage1_nan_first=s1, out_i64=o64
                ),
                hot_path="vpack final ordered top-K (fs-n7un)",
                t_metal="float",
                buf_overrides=_fk_ov,
            )
    for dim in range(128, 1025, 128):
        for sb in (False, True):
            ctx.capture_one(
                f"pq4d_maxsim_lut8_d{dim}_sb{int(sb)}", vp,
                lambda dim=dim, sb=sb: vp._build_pq4d_c16_maxsim_lut_kernel(
                    dim, subtract_cb_half_n2=not sb, q_tile=8
                ),
                hot_path="PQ4D short query LUT", t_metal="float",
                buf_overrides={"T_t": "device float*"},
            )
            for agg_max in (False, True):
                label = f"pq4d_maxsim_q8_d{dim}_sb{int(sb)}_max{int(agg_max)}"
                for flat_grid in ((False, True) if dim == 1024 else (False,)):
                    ctx.capture_one(
                        label + ("_flat" if flat_grid else ""), vp,
                        lambda dim=dim, sb=sb, agg_max=agg_max, flat=flat_grid: vp._build_pq4d_c16_maxsim_q8_kernel(
                            dim, use_scale_bias=sb, agg_max=agg_max, flat_grid=flat
                        ),
                        hot_path="PQ4D short query scorer", t_metal="float",
                        buf_overrides={
                            **vp_ov, "scale_bias": "const device half*",
                            "T_t": "const device float*", "q_const": "const device float*",
                            "q_toks_param": "const device uint*", "doc_scores": "device float*",
                        },
                    )
                ctx.capture_one(
                    label + "_cand", vp,
                    lambda dim=dim, sb=sb, agg_max=agg_max: vp._build_pq4d_c16_maxsim_q8_kernel(
                        dim, use_scale_bias=sb, agg_max=agg_max, candidates=True
                    ),
                    hot_path="PQ4D routed candidate MaxSim scorer (fs-4uyb)", t_metal="float",
                    buf_overrides={
                        **vp_ov, "scale_bias": "const device half*",
                        "T_t": "const device float*", "q_const": "const device float*",
                        "cand": "const device int*",
                        "q_toks_param": "const device uint*", "doc_scores": "device float*",
                    },
                )
    ctx.capture_one(
        "pq4d_c16_maxsim_q16_max",
        vp,
        lambda: vp._build_pq4d_c16_maxsim_kernel(512, use_scale_bias=False, agg_max=True),
        hot_path="vpack PQ4D batched MaxSim agg=max (fs-r3b0)",
        t_metal="float",
        buf_overrides={
            **vp_ov,
            "T_t": "const device float*",
            "q_const": "const device float*",
            "codes": "const device uint*",
            "doc_offsets": "const device int*",
            "q_toks_param": "const device uint*",
            "doc_scores": "device float*",
        },
    )
    for qt in (16, 32):
        for dim in (128, 512, 768, 1024, 2048):
            ctx.capture_one(
                f"vpack_fp16_maxsim_rerank_qt{qt}_d{dim}",
                vp,
                lambda dim=dim, qt=qt: vp._build_fp16_maxsim_rerank_kernel(dim, q_tile=qt),
                hot_path="vpack FP16 MaxSim rerank MMA (fs-ux5e)",
                t_metal="half",
                buf_overrides={
                    **vp_ov,
                    "Q_f16": "const device half*",
                    "doc_toks_f16": "const device half*",
                    "doc_offsets": "const device int*",
                    "cand_docs": "const device uint*",
                    "q_toks_param": "const device uint*",
                    "cand_scores": "device float*",
                },
            )
    for dim in range(128, 2049, 128):
        for tile in (16, 32):
            ctx.capture_one(
                f"vpack_grouped9_maxsim_qt{tile}_d{dim}", vp,
                lambda dim=dim, tile=tile: vp._build_fp16_maxsim_rerank_kernel(dim, tile, grouped9=True),
                hot_path="grouped9 MaxSim shortlist refinement", t_metal="half",
                buf_overrides={
                    "Q_f16": "const device half*", "high": "const device char*", "low": "const device uchar*",
                    "scales": "const device half*", "doc_offsets": "const device int*",
                    "cand_docs": "const device uint*", "q_toks_param": "const device uint*",
                    "cand_scores": "device float*",
                },
            )
    ctx.capture_one(
        "vpack_fp16_maxsim_sims_reduce",
        vp,
        lambda: vp._build_fp16_maxsim_sims_reduce_kernel(),
        hot_path="vpack FP16 MaxSim sims reduce (fs-ux5e)",
        t_metal="half",
        buf_overrides={
            **vp_ov,
            "sims_f16": "const device half*",
            "doc_offsets": "const device int*",
            "params": "const device uint*",
            "doc_scores": "device float*",
        },
    )
    from fast_search.backends import ivf_metal

    ctx.capture_one(
        "vpack_v3_ivf_radial_coarse",
        ivf_metal,
        ivf_metal._build_radial_coarse_kernel,
        hot_path="vpack Metal FP32 centroid scores for residual IVF (fs-uwa1)",
        t_metal="float",
        buf_overrides={
            "queries": "const device float*",
            "centroids": "const device float*",
            "coarse": "device float*",
        },
    )
    ivf_common_ov = {
        "q_const": "const device float*",
        "probed_lists": "const device uint*",
        "list_offsets": "const device int*",
        "vec_ids": "const device uint*",
        "cfg": "const device uint*",
        "out_keys": "device ulong*",
        "out_scores": "device float*",
        "out_ids": "device uint*",
    }
    for dim in (512, 1024):
        for m_sw in (4, 8):
            ctx.capture_one(
                f"vpack_v3_ivf_gw1b_4bq_fused_d{dim}_m{m_sw}",
                ivf_metal,
                lambda dim=dim, m_sw=m_sw: ivf_metal._build_ivf_gw1b_4bq_fused_topk_kernel(dim, m_per_subwarp=m_sw),
                hot_path="vpack Metal IVF-GW1B fused register-TopK (fs-id6i)",
                t_metal="float",
                buf_overrides={
                    **ivf_common_ov,
                    "q_planes": "const device uint*",
                    "q_delta": "const device float*",
                    "d_bits": "const device uint*",
                    "d_norms": "const device half*",
                },
            )

    # Include the singleton-list regression and both FiQA widths in the radial sweep.
    for radial, suffix in ((False, ""), (True, "_radial")):
        for dim in ((128, 384, 512, 1024) if radial else (512, 1024)):
            for m_sw in (4, 8):
                ctx.capture_one(
                    f"vpack_v3_ivf_pq4d_fused_d{dim}_m{m_sw}{suffix}",
                    ivf_metal,
                    lambda dim=dim, m_sw=m_sw, radial=radial: ivf_metal._build_ivf_pq4d_fused_topk_kernel(
                        dim, m_per_subwarp=m_sw, radial=radial
                    ),
                    hot_path="vpack Metal IVF-PQ4D fused register-TopK (fs-id6i)",
                    t_metal="float",
                    buf_overrides={
                        **ivf_common_ov,
                        "coarse": "const device float*",
                        "mu_c_norms": "const device float*",
                        "T": "const device float*",
                        "codes": "const device uint*",
                        "scale_bias": "const device half*",
                    },
                )


def _collect_fast_shared_weighted_cvp(ctx: _CollectorCtx) -> None:
    from fast_shared import weighted_cvp as wc

    wc_ov = {
        "w": "const device float*",
        "w_in": "const device float*",
        "om_cvp": "const device float*",
        "om_ev": "const device float*",
        "alphas": "const device float*",
        "params": "const device uint*",
        "codes": "device uint*",
        "scales": "device half*",
        "out_fused": "device uint*",
    }
    for bits in (2, 3):
        ctx.capture_one(
            f"e8_weighted_cvp_{bits}b",
            wc,
            lambda bits=bits: wc._get_e8_weighted_metal_kernel(bits),
            hot_path="E8 Hessian-weighted CVP",
            t_metal="float",
            buf_overrides=wc_ov,
        )
    ctx.capture_one(
        "e8_2b_wc1_c_weighted_cvp",
        wc,
        lambda: wc._get_e8_wc1_c_weighted_metal_kernel(),
        hot_path="E8-2b wc1_c weighted CVP",
        t_metal="float",
        buf_overrides=wc_ov,
    )
    ctx.capture_one(
        "l5_r4_weighted_cvp",
        wc,
        lambda: wc._get_l5_r4_weighted_metal_kernel(use_subgain=True, num_sg=4),
        hot_path="L5-R4 weighted CVP",
        t_metal="float",
        buf_overrides=wc_ov,
    )
    ctx.capture_one(
        "l5_r4_stacked_wcvp_dg1",
        wc,
        lambda: wc._get_l5_stacked_metal_kernel(box_bits=4, dual_grid=True, symmetric=True, use_subgain=True, num_sg=4),
        hot_path="L5 stacked weighted CVP",
        t_metal="float",
        buf_overrides=wc_ov,
    )


def _collect_fast_shared_xor_trellis_metal(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import xor_trellis_metal as xt

    xt_ov = {"pal_dev": "const device half2*", "packed": "const device uint*", "meta": "const device uint*"}
    for rn in (1, 2):
        for dtag, tm in (("bf16", "bfloat16_t"), ("fp16", "half")):
            ctx.capture_one(
                f"xort_qmv_L14_rn{rn}_{dtag}",
                xt,
                lambda rn=rn, dtag=dtag: xt._get_qmv_kernel(
                    mx, L=14, lut_kind="dev_h2", k_lanes=8, rn=rn, tg_simds=4, k_aligned=True, dtype_tag=dtag
                ),
                hot_path="XOR-Trellis 2.25bpw M=1 QMV",
                t_metal=tm,
                buf_overrides=xt_ov,
            )
    xt_tg_ov = {
        "packed": "const device uint*",
        "meta": "const device uint*",
        "lhs_indices": "const device uint*",
        "rhs_indices": "const device uint*",
        "params": "const device uint*",
    }
    for L in (12, 14):
        for tg_simds in (2, 4):
            for dtag, tm in (("bf16", "bfloat16_t"), ("fp16", "half")):
                ctx.capture_one(
                    f"xort_qmv_L{L}_tg_h2_rn1_sg{tg_simds}_{dtag}",
                    xt,
                    lambda L=L, tg_simds=tg_simds, dtag=dtag: xt._get_qmv_kernel(
                        mx,
                        L=L,
                        lut_kind="tg_h2",
                        k_lanes=8,
                        rn=1,
                        tg_simds=tg_simds,
                        k_aligned=True,
                        dtype_tag=dtag,
                    ),
                    hot_path="XOR-Trellis 2.25bpw M=1 QMV tg_h2 RN=1 (fs-ua9f)",
                    t_metal=tm,
                    buf_overrides=xt_tg_ov,
                )
    for L in (12, 14):
        for dtag, tm in (("bf16", "bfloat16_t"), ("fp16", "half")):
            ctx.capture_one(
                f"xort_qmv_L{L}_dev_h2_rn1_sg2_{dtag}",
                xt,
                lambda L=L, dtag=dtag: xt._get_qmv_kernel(
                    mx,
                    L=L,
                    lut_kind="dev_h2",
                    k_lanes=8,
                    rn=1,
                    tg_simds=2,
                    k_aligned=True,
                    dtype_tag=dtag,
                ),
                hot_path="XOR-Trellis 2.25bpw M=1 QMV dev_h2 RN=1 (fs-ua9f)",
                t_metal=tm,
                buf_overrides=xt_ov,
            )
    # fs-cnxx Part B: full legacy QMV (`half4_tg=False`) coverage across L in (12, 14, 16),
    # lut_kind in (dev_h2, tg_h2), kl in (2, 4, 8), rn in (1, 2), k_aligned in (True, False),
    # and dtype_tag in (bf16, f16, f32) — verifying 0 B dual-chip spill on all al0/al1 variants.
    xt_dev_ov = {
        **xt_ov,
        "lhs_indices": "const device uint*",
        "rhs_indices": "const device uint*",
        "params": "const device uint*",
    }
    for L in (12, 14, 16):
        for lut_kind in ("dev_h2", "tg_h2"):
            ov = xt_dev_ov if lut_kind == "dev_h2" else xt_tg_ov
            for kl in (2, 4, 8):
                for rn, tg_simds in ((1, 2), (2, 4)):
                    for k_al in (True, False):
                        for dtag, tm in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
                            ctx.capture_one(
                                f"xort_leg_L{L}_{lut_kind}_kl{kl}_rn{rn}_sg{tg_simds}_al{int(k_al)}_{dtag}",
                                xt,
                                lambda L=L, lut_kind=lut_kind, kl=kl, rn=rn, tg_simds=tg_simds, k_al=k_al, dtag=dtag: xt._get_qmv_kernel(
                                    mx,
                                    L=L,
                                    lut_kind=lut_kind,
                                    k_lanes=kl,
                                    rn=rn,
                                    tg_simds=tg_simds,
                                    k_aligned=k_al,
                                    dtype_tag=dtag,
                                    half4_tg=False,
                                ),
                                hot_path="XOR-Trellis 2.25bpw legacy QMV (fs-cnxx)",
                                t_metal=tm,
                                buf_overrides=ov,
                            )
    # fs-yu21 Part A (kl=8,16) + fs-4el4 (kl=2,4): native half2/half4 FMA + 1 KiB pal_tg + tg_simds=4 + RN=4 QMV
    for L in (12, 14, 16):
        for kl in (2, 4, 8, 16):
            hp = (
                "XOR-Trellis 2.25bpw half4_tg QMV RN=4 (fs-yu21)"
                if kl in (8, 16)
                else "XOR-Trellis 2.25bpw half4_tg QMV RN=4 (fs-4el4)"
            )
            for k_al in (True, False):
                for dtag, tm in (("bf16", "bfloat16_t"), ("f16", "half")):
                    ctx.capture_one(
                        f"xort_qmv_h4_L{L}_kl{kl}_rn4_sg4_al{int(k_al)}_{dtag}",
                        xt,
                        lambda L=L, kl=kl, k_al=k_al, dtag=dtag: xt._get_qmv_kernel(
                            mx,
                            L=L,
                            lut_kind="tg_h2",
                            k_lanes=kl,
                            rn=4,
                            tg_simds=4,
                            k_aligned=k_al,
                            dtype_tag=dtag,
                            half4_tg=True,
                        ),
                        hot_path=hp,
                        t_metal=tm,
                        buf_overrides=xt_tg_ov,
                    )
                    if k_al:
                        ctx.capture_one(
                            f"xort_qmv_h4_L{L}_kl{kl}_rn4_sg4_al1_t0_{dtag}",
                            xt,
                            lambda L=L, kl=kl, dtag=dtag: xt._get_qmv_kernel(
                                mx,
                                L=L,
                                lut_kind="tg_h2",
                                k_lanes=kl,
                                rn=4,
                                tg_simds=4,
                                k_aligned=True,
                                dtype_tag=dtag,
                                half4_tg=True,
                                k_has_tail=False,
                            ),
                            hot_path="XOR-Trellis 2.25bpw half4_tg QMV RN=4 t0 zero-tail (fs-bddf)",
                            t_metal=tm,
                            buf_overrides=xt_tg_ov,
                        )
    ctx.capture_one(
        "xort_dequant_L14_bf16",
        xt,
        lambda: xt._get_dequant_kernel(mx, L=14, k_aligned=True, dtype_tag="bf16"),
        hot_path="XOR-Trellis M>1 decoupled dequant",
        t_metal="bfloat16_t",
        buf_overrides=xt_ov,
    )
    for L in (12, 14):
        ctx.capture_one(
            f"xort_viterbi_L{L}",
            xt,
            lambda L=L: xt._get_viterbi_kernel(mx, L=L),
            hot_path="XOR-Trellis Viterbi quantizer",
            t_metal="float",
            buf_overrides={
                "w_in": "const device float*",
                "omega_in": "const device float*",
                "decoded_states": "const device float*",
                "params": "const device uint*",
                "recon_out": "device float*",
                "codes_out": "device uchar*",
                "bnd_out": "device uint*",
                "bp_out": "device uchar*",
            },
        )
    ctx.capture_one(
        "xort_viterbi_L16",
        xt,
        lambda: xt._get_viterbi_kernel(mx, L=16),
        hot_path="XOR-Trellis L=16 Viterbi quantizer (fs-qgwm A1)",
        t_metal="float",
        buf_overrides={
            "w_in": "const device float*",
            "omega_in": "const device float*",
            "pal16_in": "const device float*",
            "params": "const device uint*",
            "recon_out": "device float*",
            "codes_out": "device uchar*",
            "bnd_out": "device uint*",
            "bp_out": "device uchar*",
            "a_work": "device half*",
        },
    )
    ctx.capture_one(
        "xort_select_pack_gpu",
        xt,
        lambda: xt._get_select_pack_kernel(mx),
        hot_path="XOR-Trellis GPU alpha-select & bit-pack (fs-qgwm A1)",
        t_metal="uint",
        buf_overrides={
            "w_raw_in": "const device float*",
            "om_prob_in": "const device float*",
            "recons_in": "const device float*",
            "codes_in": "const device uchar*",
            "bnds_in": "const device uint*",
            "params": "const device uint*",
            "packed_out": "device uint*",
            "meta_out": "device uint*",
        },
    )
    for L in (12, 14, 16):
        for k_al in (True, False):
            for dtag, tm in (("bf16", "bfloat16_t"), ("f16", "half")):
                ctx.capture_one(
                    f"xort_g128_dequant_active_l{L}_al{int(k_al)}_{dtag}",
                    xt,
                    lambda L=L, k_al=k_al, dtag=dtag: xt._get_dequant_active_kernel(
                        mx, L=L, k_aligned=k_al, dtype_tag=dtag
                    ),
                    hot_path="XOR-Trellis active-expert MoE dequant (fs-qgwm A3)",
                    t_metal=tm,
                    buf_overrides={
                        "packed": "const device uint*",
                        "meta": "const device uint*",
                        "active_experts": "const device uint*",
                        "params": "const device uint*",
                    },
                )
    for L in (12, 14):
        for dtag, tm in (("bf16", "bfloat16_t"), ("fp16", "half")):
            ctx.capture_one(
                f"xort_rtile4_L{L}_tg_{dtag}",
                xt,
                lambda L=L, dtag=dtag: xt._get_rtile4_kernel(mx, L=L, dtype_tag=dtag),
                hot_path="XOR-Trellis 2.25bpw R_tile=4 dense verify (fs-wg5y)",
                t_metal=tm,
                buf_overrides={
                    "packed": "const device uint*",
                    "meta": "const device uint*",
                    "params": "const device uint*",
                },
            )


def _collect_fast_shared_xort3_metal(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import xort3_metal as x3

    x3_ov = {
        "packed": "const device uint*",
        "meta": "const device uint*",
        "pal_dev": "const device half*",
        "params": "const device uint*",
    }
    for dtag, tm in (("bf16", "bfloat16_t"), ("fp16", "half")):
        ctx.capture_one(
            f"xort3_qmv_L12_tg_{dtag}",
            x3,
            lambda dtag=dtag: x3._get_qmv_m1_kernel(mx, dtype_tag=dtag),
            hot_path="xort3_g128 3.25bpw M=1..2 QMV C2_ub2_L12 K%64 (fs-wg5y / fs-2r6g)",
            t_metal=tm,
            buf_overrides=x3_ov,
        )
        ctx.capture_one(
            f"xort3_rtile4_L12_tg_{dtag}",
            x3,
            lambda dtag=dtag: x3._get_rtile4_kernel(mx, dtype_tag=dtag),
            hot_path="xort3_g128 3.25bpw M=3..15 R_tile=4 dense verify K%64 (fs-wg5y / fs-2r6g)",
            t_metal=tm,
            buf_overrides=x3_ov,
        )
    for k_al in (True, False):
        for dtag, tm in (("bf16", "bfloat16_t"), ("fp16", "half"), ("f32", "float")):
            ctx.capture_one(
                f"xort3_dequant_L12_al{int(k_al)}_{dtag}",
                x3,
                lambda k_al=k_al, dtag=dtag: x3._get_dequant_kernel(
                    mx, k_aligned=k_al, dtype_tag=dtag
                ),
                hot_path="xort3_g128 3.25bpw M>=16 decoupled dequant (fs-wg5y)",
                t_metal=tm,
                buf_overrides=x3_ov,
            )
    ctx.capture_one(
        "xort3_viterbi_L12",
        x3,
        lambda: x3._get_viterbi_kernel(mx),
        hot_path="xort3_g128 L_c01=12 1024-state FP32 Viterbi encoder (fs-wg5y)",
        t_metal="float",
        buf_overrides={
            "w_in": "const device float*",
            "omega_in": "const device float*",
            "ds_b0": "const device float*",
            "ds_b1": "const device float*",
            "params": "const device uint*",
            "recon_out": "device float*",
            "codes_out": "device uchar*",
            "bnd_out": "device uint*",
            "bp_out": "device uchar*",
        },
    )


def _collect_fast_gemma4_kernels(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_gemma4 import kernels as g4k

    g4_ov_i8 = {
        "q": "const device bfloat16_t*",
        "k_sys": "const device bfloat16_t*",
        "v_sys": "const device bfloat16_t*",
        "k_doc": "const device int8_t*",
        "v_doc": "const device int8_t*",
        "k_s_doc": "const device half*",
        "v_s_doc": "const device half*",
        "off_b": "const device int*",
        "slot_idx": "const device int*",
        "meta": "const device int*",
        "o_part": "device bfloat16_t*",
        "ml_part": "device float*",
    }
    g4_ov_bf16 = {
        "q": "const device bfloat16_t*",
        "k_sys": "const device bfloat16_t*",
        "v_sys": "const device bfloat16_t*",
        "k_doc": "const device bfloat16_t*",
        "v_doc": "const device bfloat16_t*",
        "off_b": "const device int*",
        "slot_idx": "const device int*",
        "meta": "const device int*",
        "o_part": "device bfloat16_t*",
        "ml_part": "device float*",
    }
    for label, fn_call, ov in (
        ("g4_prefix_slot_part_d256_i8", lambda: g4k._get_prefix_slot_part_kernel(256, 8, 1, True, False), g4_ov_i8),
        ("g4_prefix_slot_part_d512_i8", lambda: g4k._get_prefix_slot_part_kernel(512, 8, 1, True, False), g4_ov_i8),
        ("g4_prefix_slot_part_d256_bf16", lambda: g4k._get_prefix_slot_part_kernel(256, 8, 1, False, False), g4_ov_bf16),
        ("g4_prefix_ragged_part_d256", lambda: g4k._get_prefix_ragged_part_kernel(256, 8, 1, False), g4_ov_bf16),
        ("g4_slot_reduce_vec4_d256", lambda: g4k._get_slot_reduce_kernel_vec4(256, 8), {"o_part": "const device bfloat16_t*", "ml_part": "const device float*", "out": "device bfloat16_t*"}),
        ("g4_prefix_ragged_reduce_q8", lambda: g4k._get_prefix_ragged_reduce_kernel(8), {"o_part": "const device bfloat16_t*", "ml_part": "const device float*", "out": "device bfloat16_t*"}),
        ("g4_ragged_qkv_d256", lambda: g4k._get_ragged_qkv_kernel(256, 8, 1, False), {}),
        ("g4_ragged_q_d256", lambda: g4k._get_ragged_q_kernel(256, 8), {}),
        ("g4_ragged_kv_only_d256", lambda: g4k._get_ragged_kv_only_kernel(256, 1, False), {}),
        (
            "g4_quantize_kv_pair_d256",
            lambda: g4k._get_quantize_kv_pair_kernel(256),
            {
                "k_in": "const device bfloat16_t*",
                "v_in": "const device bfloat16_t*",
                "k_q": "device int8_t*",
                "v_q": "device int8_t*",
                "k_s": "device half*",
                "v_s": "device half*",
            },
        ),
        ("g4_softcap_argmax", lambda: g4k._get_softcap_argmax_telem_kernel(262144, 262144, 30.0, False), {"raw_lg": "const device bfloat16_t*", "out_idx": "device int*", "stats": "device float*"}),
        ("g4_softcap_argmax_plain", lambda: g4k._get_softcap_argmax_plain_kernel(262144, 262144, 30.0), {"raw_lg": "const device bfloat16_t*", "out_idx": "device int*"}),
        ("g4_softcap_argmax_telem_m1", lambda: g4k._get_softcap_argmax_telem_kernel(262144, 262144, 30.0, True), {"raw_lg": "const device bfloat16_t*", "valid_mask": "const device uint*", "out_idx": "device int*", "stats": "device float*"}),
        ("g4_softcap_argmax_sv1_plain", lambda: g4k._get_softcap_argmax_splitv_stage1_kernel(262144, 262144, 30.0, want_telem=False, has_mask=False), {"raw_lg": "const device bfloat16_t*", "part_idx": "device int*", "part_val": "device float*"}),
        ("g4_softcap_argmax_sv1_telem_m0", lambda: g4k._get_softcap_argmax_splitv_stage1_kernel(262144, 262144, 30.0, want_telem=True, has_mask=False), {"raw_lg": "const device bfloat16_t*", "part_idx": "device int*", "part_stats": "device float*"}),
        ("g4_softcap_argmax_sv1_telem_m1", lambda: g4k._get_softcap_argmax_splitv_stage1_kernel(262144, 262144, 30.0, want_telem=True, has_mask=True), {"raw_lg": "const device bfloat16_t*", "valid_mask": "const device uint*", "part_idx": "device int*", "part_stats": "device float*"}),
        ("g4_softcap_argmax_sv2_plain", lambda: g4k._get_softcap_argmax_splitv_stage2_kernel(want_telem=False, has_mask=False), {"part_idx": "const device int*", "part_val": "const device float*", "out_idx": "device int*"}),
        ("g4_softcap_argmax_sv2_telem_m0", lambda: g4k._get_softcap_argmax_splitv_stage2_kernel(want_telem=True, has_mask=False), {"part_idx": "const device int*", "part_stats": "const device float*", "out_idx": "device int*", "stats": "device float*"}),
        ("g4_softcap_argmax_sv2_telem_m1", lambda: g4k._get_softcap_argmax_splitv_stage2_kernel(want_telem=True, has_mask=True), {"part_idx": "const device int*", "part_stats": "const device float*", "out_idx": "device int*", "stats": "device float*"}),
    ):
        ctx.capture_one(
            label,
            g4k,
            fn_call,
            hot_path="Gemma-4 decode/prefill hot path",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=ov,
        )
    # Also capture mqa_sdpa_keqv_v_only_slot (VarA_v3c) via _CaptureStop
    q_d = mx.zeros((1, 1, 8, 512), dtype=mx.bfloat16, stream=mx.cpu)
    v_sys = mx.zeros((8, 512), dtype=mx.bfloat16, stream=mx.cpu)
    v_doc = mx.zeros((1, 8, 1, 512), dtype=mx.bfloat16, stream=mx.cpu)
    w_kn = mx.zeros((512,), dtype=mx.bfloat16, stream=mx.cpu)
    inv_freq = mx.zeros((64,), dtype=mx.float32, stream=mx.cpu)
    off_b = mx.zeros((1,), dtype=mx.int32, stream=mx.cpu)
    slot_idx = mx.zeros((1,), dtype=mx.int32, stream=mx.cpu)
    meta = mx.zeros((8,), dtype=mx.int32, stream=mx.cpu)
    ctx.capture_one(
        "g4_mqa_sdpa_keqv_v_only_slot_d512",
        g4k,
        lambda: g4k.mqa_sdpa_keqv_v_only_slot(q_d, v_sys, v_doc, w_kn, inv_freq, off_b, slot_idx, 4, meta),
        hot_path="Gemma-4 VarA_v3c keqv v_only slot SDPA",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **g4_ov_bf16,
            "q_in": "const device bfloat16_t*",
            "w_kn": "const device bfloat16_t*",
            "inv_freq": "const device float*",
            "v_s_doc": "const device half*",
            "o_part": "device bfloat16_t*",
        },
        stop_after=1,
    )
    # Capture remaining build-and-launch Gemma-4 kernels via CPU dummy tensors + _CaptureStop (zero GPU dispatch).
    z_bf = lambda shape: mx.zeros(shape, dtype=mx.bfloat16, stream=mx.cpu)
    z_i8 = lambda shape: mx.zeros(shape, dtype=mx.int8, stream=mx.cpu)
    z_f16 = lambda shape: mx.zeros(shape, dtype=mx.float16, stream=mx.cpu)
    z_i32 = lambda shape: mx.zeros(shape, dtype=mx.int32, stream=mx.cpu)
    ctx.capture_one(
        "g4_dequant_kv_pair_i8_bf16_d256",
        g4k,
        lambda: g4k.dequant_kv_pair_i8_bf16(z_i8((1, 4, 1, 256)), z_f16((1, 4, 1)), z_i8((1, 4, 1, 256)), z_f16((1, 4, 1))),
        hot_path="Gemma-4 INT8 KV pair dequant",
        t_metal="bfloat16_t",
        buf_overrides={
            "kq": "const device int8_t*",
            "ks": "const device half*",
            "vq": "const device int8_t*",
            "vs": "const device half*",
            "kd": "device bfloat16_t*",
            "vd": "device bfloat16_t*",
        },
        stop_after=1,
    )
    ctx.capture_one(
        "g4_fused_norm_add_norm_d256",
        g4k,
        lambda: g4k.fused_norm_add_norm(z_bf((1, 1, 256)), z_bf((1, 1, 256)), z_bf((256,)), z_bf((256,))),
        hot_path="Gemma-4 fused post-RMSNorm + res + pre-RMSNorm",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            "res": "const device bfloat16_t*",
            "x": "const device bfloat16_t*",
            "w_post": "const device bfloat16_t*",
            "w_next": "const device bfloat16_t*",
            "h_out": "device bfloat16_t*",
            "pre_out": "device bfloat16_t*",
        },
        stop_after=1,
    )
    ctx.capture_one(
        "g4_fused_ple_geglu_indexed_d256",
        g4k,
        lambda: g4k.fused_ple_geglu_indexed(z_bf((1, 1, 256)), z_bf((1, 1, 4, 256)), z_i32((1,))),
        hot_path="Gemma-4 indexed PLE GeGLU",
        t_metal="bfloat16_t",
        buf_overrides={
            "gate": "const device bfloat16_t*",
            "pli": "const device bfloat16_t*",
            "layer_idx": "const device int*",
            "out": "device bfloat16_t*",
        },
        stop_after=1,
    )
    ctx.capture_one(
        "g4_fused_qkv_packed_norm_rope_d256",
        g4k,
        lambda: g4k.fused_qkv_packed_norm_rope(
            z_bf((1, 1, 10 * 256)), z_bf((256,)), z_bf((256,)), inv_freq, 0, n_q=8, n_kv=1
        ),
        hot_path="Gemma-4 fused packed QKV norm + RoPE",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            "qkv_raw": "const device bfloat16_t*",
            "w_qn": "const device bfloat16_t*",
            "w_kn": "const device bfloat16_t*",
            "inv_freq": "const device float*",
            "off_lq": "const device int*",
            "q_out": "device bfloat16_t*",
            "k_out": "device bfloat16_t*",
            "v_out": "device bfloat16_t*",
        },
        stop_after=1,
    )
    ctx.capture_one(
        "g4_fused_res_rms_norm_d256",
        g4k,
        lambda: g4k.fused_res_rms_norm(z_bf((1, 1, 256)), z_bf((1, 1, 256)), z_bf((256,))),
        hot_path="Gemma-4 fused residual + RMSNorm",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            "res": "const device bfloat16_t*",
            "x": "const device bfloat16_t*",
            "w": "const device bfloat16_t*",
            "out": "device bfloat16_t*",
        },
        stop_after=1,
    )
    ctx.capture_one(
        "g4_gather_dequant_kv_pair_i8_bf16_d256",
        g4k,
        lambda: g4k.gather_dequant_kv_pair_i8_bf16(
            z_i8((2, 4, 1, 256)), z_f16((2, 4, 1)), z_i8((2, 4, 1, 256)), z_f16((2, 4, 1)), z_i32((1,)), z_i32((2,))
        ),
        hot_path="Gemma-4 gathered INT8 KV pair dequant",
        t_metal="bfloat16_t",
        buf_overrides={
            "k_c": "const device int8_t*",
            "ks_c": "const device half*",
            "v_c": "const device int8_t*",
            "vs_c": "const device half*",
            "b_idx": "const device int*",
            "p_slots": "const device int*",
            "kd": "device bfloat16_t*",
            "vd": "device bfloat16_t*",
        },
        stop_after=1,
    )
    ctx.capture_one(
        "g4_gather_dequant_v_only_i8_bf16_d256",
        g4k,
        lambda: g4k.gather_dequant_v_only_i8_bf16(z_i8((2, 4, 1, 256)), z_f16((2, 4, 1)), z_i32((1,)), z_i32((2,))),
        hot_path="Gemma-4 gathered INT8 V-only dequant",
        t_metal="bfloat16_t",
        buf_overrides={
            "v_c": "const device int8_t*",
            "vs_c": "const device half*",
            "b_idx": "const device int*",
            "p_slots": "const device int*",
            "vd": "device bfloat16_t*",
        },
        stop_after=1,
    )
    ctx.capture_one(
        "g4_quantize_v_only_i8_d256",
        g4k,
        lambda: g4k.quantize_v_only_i8(z_bf((1, 4, 256))),
        hot_path="Gemma-4 V-only INT8 quantizer",
        t_metal="bfloat16_t",
        buf_overrides={
            "v_in": "const device bfloat16_t*",
            "v_q": "device int8_t*",
            "v_s": "device half*",
        },
        stop_after=1,
    )


def _collect_fast_gemma4_block_isolated(ctx: _CollectorCtx) -> None:
    from fast_gemma4 import block_isolated as bi

    bi_ov = {
        "qkv": "const device bfloat16_t*",
        "q_in": "const device bfloat16_t*",
        "kv": "const device bfloat16_t*",
        "wq": "const device bfloat16_t*",
        "wk": "const device bfloat16_t*",
        "inv_freq": "const device float*",
        "pos_ids": "const device int*",
        "eps": "const device float*",
        "q_out": "device bfloat16_t*",
        "k_out": "device bfloat16_t*",
        "v_out": "device bfloat16_t*",
    }
    ctx.capture_one(
        "bi_pos_qkv_d256_q8_kv1",
        bi,
        lambda: bi._get_pos_qkv_kernel(256, 8, 1, False),
        hot_path="Gemma-4 block-isolated pos QKV",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=bi_ov,
    )
    ctx.capture_one(
        "bi_pos_q_d256_q8",
        bi,
        lambda: bi._get_pos_q_kernel(256, 8),
        hot_path="Gemma-4 block-isolated pos Q",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=bi_ov,
    )
    ctx.capture_one(
        "bi_pos_kv_only_d256_kv1",
        bi,
        lambda: bi._get_pos_kv_only_kernel(256, 1, False),
        hot_path="Gemma-4 block-isolated pos KV-only",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=bi_ov,
    )


def _collect_fast_qwen4_qsa_prefill(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import _qsa_prefill as qp

    qp_td = {"T": "bfloat16_t", "SPARSE": "true", "RATIO": "4", "TOPK": "512", "KV_HEADS": "2", "NUM_SPLITS": "1"}
    ctx.capture_one(
        "qsa_prefill_base",
        qp,
        lambda: qp._kernel(),
        hot_path="Qwen4 QSA prefill base",
        t_metal="bfloat16_t",
        template_defs=qp_td,
    )
    for bits in (4, 8):
        ctx.capture_one(
            f"qsa_prefill_q{bits}",
            qp,
            lambda b=bits: qp._quant_kernel(b, False),
            hot_path="Qwen4 QSA prefill quantized",
            t_metal="bfloat16_t",
            template_defs=qp_td,
        )
    ctx.capture_one(
        "qsa_prefill_splitk_reduce",
        qp,
        lambda: qp._splitk_reduce_kernel(),
        hot_path="Qwen4 QSA prefill Split-K reduce",
        t_metal="bfloat16_t",
        template_defs=qp_td,
    )
    ctx.capture_one(
        "qsa_prefill_gqa8_bf16",
        qp,
        lambda: qp._gqa8_bf16_kernel(False),
        hot_path="Qwen4 QSA prefill GQA8 BF16",
        t_metal="bfloat16_t",
        template_defs=qp_td,
    )
    for bits in (4, 8):
        ctx.capture_one(
            f"qsa_prefill_gqa8_q{bits}",
            qp,
            lambda b=bits: qp._gqa8_quant_kernel(b, False),
            hot_path="Qwen4 QSA prefill GQA8 quantized",
            t_metal="bfloat16_t",
            template_defs=qp_td,
        )
    for b, nsg in ((16, 4), (8, 4), (4, 2)):
        ctx.capture_one(
            f"qsa_prefill_mma_b{b}_sg{nsg}",
            qp,
            lambda b=b, nsg=nsg: qp._gqa8_mma_kernel(b, nsg),
            hot_path="Qwen4 QSA MMA prefill (fs-nje0)",
            t_metal="bfloat16_t",
            template_defs=qp_td,
        )
    for b in (4, 8):
        ctx.capture_one(
            f"qsa_prefill_mma_b{b}_sg4_win",
            qp,
            lambda b=b: qp._gqa8_mma_kernel(b, 4, has_bf16_window=True),
            hot_path="Qwen4 QSA MMA prefill BF16 window (fs-1wj2)",
            t_metal="bfloat16_t",
            template_defs=qp_td,
        )


def _collect_fast_qwen4_qsa(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import qsa

    ctx.capture_one(
        "qwen4_mrope",
        qsa,
        lambda: qsa._rotary_kernel(),
        hot_path="Qwen4 MRoPE",
        t_metal="bfloat16_t",
        template_defs={"ACT": "bfloat16_t", "HALF": "32", "MULTI": "false"},
        buf_overrides={
            "x": "const device bfloat16_t*",
            "positions": "const device int*",
            "w_u32": "const device uint*",
            "selector": "const device int*",
            "y": "device bfloat16_t*",
        },
    )


def _collect_fast_qwen4_decode_kernels(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import _decode_kernels as q4d

    q4d_td = {
        "T": "bfloat16_t",
        "EPS_BITS": "0x358637bdu",
        "WIDTH": "2048",
        "STREAMS": "4",
        "EXPERTS": "8",
        "TOPK": "8",
        "NUM_EXPERTS": "128",
        "SHARED_DIM": "512",
        "IN_D": "2048",
        "OUT_D": "512",
        "HEADS": "16",
        "KV_HEADS": "2",
        "HEAD_DIM": "256",
        "ROT_DIM": "64",
        "GROUP_SIZE": "64",
        "BITS": "4",
    }
    q4d_ov = {
        "hyper": "const device bfloat16_t*",
        "norm_w": "const device bfloat16_t*",
        "branch": "const device bfloat16_t*",
        "gates": "const device float*",
        "expert": "const device bfloat16_t*",
        "scores": "const device float*",
        "shared": "const device bfloat16_t*",
        "shared_gate": "const device float*",
        "inv_order": "const device int*",
        "logits": "const device float*",
        "x": "const device bfloat16_t*",
        "sg_w": "const device bfloat16_t*",
        "weight": "const device uint*",
        "scales": "const device bfloat16_t*",
        "biases": "const device bfloat16_t*",
        "normed": "device bfloat16_t*",
        "written": "device bfloat16_t*",
        "indices": "device int*",
        "stats": "device float*",
        "low": "device bfloat16_t*",
        "inject": "device bfloat16_t*",
        "mixed": "device bfloat16_t*",
        "up": "const device bfloat16_t*",
        "y": "const device bfloat16_t*",
        "z": "const device bfloat16_t*",
        "w": "const device bfloat16_t*",
        "out": "device bfloat16_t*",
        "q_gate": "const device bfloat16_t*",
        "k_raw": "const device bfloat16_t*",
        "q_scale": "const device bfloat16_t*",
        "k_scale": "const device bfloat16_t*",
        "w_u32": "const device uint*",
        "pos_arr": "const device int*",
        "q_out": "device bfloat16_t*",
        "gate_out": "device bfloat16_t*",
        "k_out": "device bfloat16_t*",
        "attn_out": "const device bfloat16_t*",
        "gate": "const device bfloat16_t*",
        "blocks": "const device int*",
        "complete": "const device int*",
        "ends": "const device int*",
        "padding": "const device int*",
        "params": "const device int*",
    }
    for kname in (
        "hc_norm",
        "hc_write_norm",
        "moe_write_norm",
        "moe_write_norm_fp32",
        "moe_route_fp32",
        "moe_write_norm_t_fp32",
        "moe_write_only_t_fp32",
        "hc_down_inject",
        "hc_up_mix",
        "gdn_rms_gate",
        "moe_route",
        "qsa_prep",
        "qsa_gate",
        "hc_read_t",
        "hc_write_norm_t",
        "moe_write_norm_t",
        "moe_write_only_t",
        "qsa_build_mask",
    ):
        ov = dict(q4d_ov)
        if kname in ("hc_down_inject", "hc_up_mix", "hc_read_t"):
            ov["normed"] = "const device bfloat16_t*"
        if kname == "hc_up_mix":
            ov["low"] = "const device bfloat16_t*"
        if kname == "moe_route":
            ov["scores"] = "device bfloat16_t*"
            ov["shared_gate"] = "device bfloat16_t*"
        if kname in (
            "moe_write_norm",
            "moe_write_norm_fp32",
            "moe_write_norm_t",
            "moe_write_norm_t_fp32",
            "moe_write_only_t",
            "moe_write_only_t_fp32",
            "hc_write_norm_t",
        ):
            ov["gates"] = "const device bfloat16_t*"
        if kname in ("moe_write_norm", "moe_write_norm_t", "moe_write_only_t"):
            ov["scores"] = "const device bfloat16_t*"
            ov["shared_gate"] = "const device bfloat16_t*"
        if kname == "qsa_prep":
            ov["q_scale"] = "const device float*"
            ov["k_scale"] = "const device float*"
        if kname == "qsa_build_mask":
            ov["out"] = "device bfloat16_t*"
        ctx.capture_one(
            f"q4_b1_{kname}",
            q4d,
            lambda kn=kname: q4d._kernel(kn),
            hot_path="Qwen4 B=1 decode fused kernel",
            t_metal="bfloat16_t",
            template_defs=q4d_td,
            buf_overrides=ov,
        )


def _collect_fast_qwen4_head(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import _head as q4h

    ctx.capture_one(
        "bf16_output_tiles",
        q4h,
        lambda: q4h._bf16_tiles_kernel(),
        hot_path="Qwen4 BF16 LM-head tile argmax",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "TELEMETRY": "true", "MASKED": "true"},
        buf_overrides={
            "x": "const device bfloat16_t*",
            "weight": "const device bfloat16_t*",
            "allowed": "const device uchar*",
            "winner": "device int*",
            "summary": "device float*",
        },
    )
    for nr in (1, 4):
        ctx.capture_one(
            f"q6_g64_argmax_r{nr}_d2048",
            q4h,
            lambda nr=nr: q4h._q6_g64_argmax_rows_kernel(nr, 2048),
            hot_path="Qwen4 Q6 LM-head fused argmax",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t", "ACTIVE_ROWS": "262144"},
            buf_overrides={
                "x": "const device bfloat16_t*",
                "weight": "const device uint*",
                "scales": "const device bfloat16_t*",
                "biases": "const device bfloat16_t*",
                "tile_winners": "device int*",
                "tile_scores": "device bfloat16_t*",
            },
        )
    for k_out in (1, 16, 32):
        ctx.capture_one(
            f"q6_g64_topk_p1_r64_d2048_k{k_out}",
            q4h,
            lambda: q4h._q6_g64_topk_pass1_kernel(2048),
            hot_path="Qwen4 Q6 LM-head fused tiled top-k pass 1",
            t_metal="bfloat16_t",
            template_defs={
                "ACTIVE_ROWS": "248077",
                "K_OUT": str(k_out),
            },
            buf_overrides={
                "x": "const device bfloat16_t*",
                "weight": "const device uint*",
                "scales": "const device bfloat16_t*",
                "biases": "const device bfloat16_t*",
                "tile_keys": "device uint*",
                "tile_ids": "device int*",
            },
        )
    for chunks_per_sg in (2, 4, 8):
        for k_out in (1, 16, 32):
            ctx.capture_one(
                f"topk_reduce_c{chunks_per_sg}_k{k_out}",
                q4h,
                lambda: q4h._topk_reduce_kernel(),
                hot_path="Qwen4 Q6 LM-head fused tiled top-k hierarchical reduce",
                t_metal="uint",
                template_defs={
                    "K_OUT": str(k_out),
                    "CHUNKS_PER_SG": str(chunks_per_sg),
                },
                buf_overrides={
                    "in_keys": "const device uint*",
                    "in_ids": "const device int*",
                    "out_keys": "device uint*",
                    "out_ids": "device int*",
                },
            )


def _collect_fast_qwen4_qsa_indexer_metal(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import _qsa_indexer_metal as qim

    ctx.capture_one(
        "qsa_indexer_score_bf16_mma",
        qim,
        lambda: qim._build_qsa_indexer_score_bf16_mma_kernel(),
        hot_path="Qwen4 QSA BF16 MMA indexer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            "Q": "const device bfloat16_t*",
            "K": "const device bfloat16_t*",
            "complete": "const device int*",
            "scores": "device float*",
        },
    )


def _collect_fast_qwen4_ple(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import ple

    ctx.capture_one(
        "qwen4_ple_depthwise",
        ple,
        lambda: ple._conv_kernel(),
        hot_path="Qwen4 PLE depthwise conv",
        t_metal="bfloat16_t",
        template_defs={"ACT": "bfloat16_t", "K": "4", "D": "1"},
        buf_overrides={"x": "const device bfloat16_t*", "weight": "const device bfloat16_t*", "out": "device bfloat16_t*"},
    )
    for num_shards in (1, 2, 3, 4):
        for has_scale in (False, True):
            buf_ov = {
                "row_ids": "const device int64_t*",
                "chunk_ends": "const device int64_t*",
                "out": "device uint16_t*",
            }
            for k in range(num_shards):
                buf_ov[f"w{k}"] = "const device uint32_t*"
                buf_ov[f"s{k}"] = "const device uint16_t*"
                buf_ov[f"b{k}"] = "const device uint16_t*"
            if has_scale:
                buf_ov["weight_scale"] = "const device float*"
            ctx.capture_one(
                f"qwen4_sharded_ple_q4_g32_k{num_shards}_{'s1' if has_scale else 's0'}",
                ple,
                lambda ns=num_shards, hs=has_scale: ple._sharded_ple_q4_g32_kernel(ns, hs),
                hot_path=f"Qwen4 resident sharded PLE Q4_g32 (k={num_shards}, scale={int(has_scale)})",
                t_metal="uint16_t",
                buf_overrides=buf_ov,
            )


def _collect_fast_pplx_gpu(ctx: _CollectorCtx) -> None:
    from fast_pplx import gpu as pg

    pg_ov = {
        "q": "const device float*",
        "k": "const device float*",
        "v": "const device float*",
        "g": "const device float*",
        "beta": "const device float*",
        "state_in": "const device float*",
        "state_out": "device float*",
        "state_q_in": "const device int8_t*",
        "state_q_out": "device int8_t*",
        "state_s_in": "const device bfloat16_t*",
        "state_s_out": "device bfloat16_t*",
        "state_codes_in": "const device int8_t*",
        "state_codes_out": "device int8_t*",
        "state_scales_in": "const device bfloat16_t*",
        "state_scales_out": "device bfloat16_t*",
        "mask": "const device int*",
        "flags": "const device uchar*",
        "seg_id": "const device int*",
        "y": "device float*",
        "state": "const device float*",
        "Rows_arr": "const device int*",
        "codes": "device int8_t*",
        "scales": "device bfloat16_t*",
        "x": "const device float*",
        "z": "const device float*",
        "w": "const device float*",
        "eps_arr": "const device float*",
        "out": "device float*",
        "gate_up": "const device float*",
        "conv_state_in": "const device float*",
        "conv_w": "const device float*",
        "inv_scale": "const device float*",
        "T_arr": "const device int*",
        "NBlk_arr": "const device int*",
        "q_out": "device float*",
        "k_out": "device float*",
        "v_out": "device float*",
        "conv_state_out": "device float*",
        "QKV": "const device float*",
        "Wq": "const device float*",
        "Wk": "const device float*",
        "C": "const device float*",
        "S_sin": "const device float*",
        "Eps": "const device float*",
        "Dims": "const device int*",
        "Q": "device float*",
        "K": "device float*",
        "V": "device float*",
        "Gate": "device float*",
    }
    pg_td = {
        "InT": "float",
        "StT": "float",
        "OutT": "float",
        "StInT": "float",
        "StOutT": "float",
        "WgtT": "float",
        "Hv": "16",
        "Hk": "8",
        "Dk": "128",
        "Dv": "128",
        "TILE_ROWS": "4",
        "TG_DV": "16",
    }
    ctx.capture_one(
        "pplx_gdn_step",
        pg,
        lambda: pg._make_gated_delta_kernel(False),
        hot_path="pplx GDN step",
        t_metal="float",
        template_defs=pg_td,
        buf_overrides={**pg_ov, "T": "const constant int&"},
    )
    for seg, si8 in ((False, False), (True, False), (False, True)):
        ctx.capture_one(
            f"pplx_gdn_staged_seg{int(seg)}_i8{int(si8)}",
            pg,
            lambda seg=seg, si8=si8: pg._make_gated_delta_staged_kernel(segmented=seg, state_i8=si8),
            hot_path="pplx GDN staged shared",
            t_metal="float",
            template_defs=pg_td,
            buf_overrides=pg_ov,
        )
    ctx.capture_one(
        "pplx_gdn_state_quant_i8",
        pg,
        lambda: pg._make_gdn_state_quantize_i8_kernel(),
        hot_path="pplx GDN state quant",
        t_metal="float",
        template_defs={"InT": "float", "Dk": "128"},
        buf_overrides=pg_ov,
    )
    ctx.capture_one(
        "pplx_gdn_state_dequant_i8",
        pg,
        lambda: pg._make_gdn_state_dequantize_i8_kernel(),
        hot_path="pplx GDN state dequant",
        t_metal="float",
        template_defs={"OutT": "float", "Dk": "128"},
        buf_overrides={**pg_ov, "codes": "const device int8_t*", "scales": "const device bfloat16_t*", "state": "device float*"},
    )
    ctx.capture_one(
        "pplx_conv_silu_qknorm",
        pg,
        lambda: pg._make_conv_silu_qknorm_kernel(),
        hot_path="pplx conv+silu+qknorm",
        t_metal="float",
        template_defs={"InT": "float", "StInT": "float", "StOutT": "float", "WgtT": "float", "Hk": "8", "Hv": "16", "Dk": "128", "Dv": "128", "T_BLK": "16"},
        buf_overrides=pg_ov,
        precision_contract=_ACT_SAFE_CONTRACTS,
    )
    ctx.capture_one(
        "pplx_rms_norm_f32",
        pg,
        lambda: pg._make_rms_norm_kernel(),
        hot_path="pplx RMSNorm",
        t_metal="float",
        template_defs={"T": "float", "WgtT": "float", "D": "1024"},
        buf_overrides=pg_ov,
    )
    ctx.capture_one(
        "pplx_gated_rms_norm_f32",
        pg,
        lambda: pg._make_gated_rms_norm_kernel(),
        hot_path="pplx gated RMSNorm",
        t_metal="float",
        template_defs={"T": "float", "WgtT": "float", "D": "128"},
        buf_overrides=pg_ov,
        precision_contract=_ACT_SAFE_CONTRACTS,
    )
    ctx.capture_one(
        "pplx_swiglu_split_x4",
        pg,
        lambda: pg._make_swiglu_split_kernel(),
        hot_path="pplx SwiGLU split",
        t_metal="float",
        template_defs={"T": "float", "H": "3072"},
        buf_overrides=pg_ov,
        precision_contract=_ACT_SAFE_CONTRACTS,
    )
    ctx.capture_one(
        "pplx_qkv_norm_rope",
        pg,
        lambda: pg._get_pplx_qkv_norm_rope_kernel(),
        hot_path="pplx QKV+norm+RoPE",
        t_metal="float",
        template_defs={"T": "float"},
        buf_overrides=pg_ov,
    )


def _collect_fast_qwen3_rolling(ctx: _CollectorCtx) -> None:
    from fast_qwen3 import rolling as q3r

    q3_ov = {
        "q": "const device bfloat16_t*",
        "k_buf": "const device bfloat16_t*",
        "v_buf": "const device bfloat16_t*",
        "slot_ids": "const device int*",
        "valid_lens": "const device int*",
        "params": "const device int*",
        "scale_arr": "const device float*",
        "o_part": "device float*",
        "ml_part": "device float*",
        "out": "device bfloat16_t*",
    }
    ctx.capture_many(
        q3r,
        lambda: q3r._get_flash_decode_kernels(),
        hot_path="Qwen3 rolling FlashDecode",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "N_Q": "16", "N_KV": "4", "HD": "128"},
        buf_overrides=q3_ov,
        per_name_overrides={
            "fast_qwen3_flash_decode_split_p2": {
                "buf_overrides": {"o_part": "const device float*", "ml_part": "const device float*"}
            }
        },
    )
    hyd_ov = {
        "q": "const device bfloat16_t*",
        "k_buf": "const device bfloat16_t*",
        "v_buf": "const device bfloat16_t*",
        "slot_ids": "const device int*",
        "valid_lens": "const device int*",
        "params": "const device uint*",
        "scale_arr": "const device float*",
        "parts": "const device float*",
        "logs": "device float*",
        "out": "device float*",
        "lse": "device float*",
    }
    ctx.capture_many(
        q3r,
        lambda: q3r._get_hydragen_decode_kernels(),
        prefix="hydragen_r4/",
        hot_path="Qwen3 rolling Hydragen D256 GQA4",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "ROWS": "4"},
        buf_overrides=hyd_ov,
        per_name_overrides={
            "fast_qwen3_hydragen_p2": {
                "buf_overrides": {
                    "parts": "const device float*",
                    "logs": "const device float*",
                    "params": "const device uint*",
                    "out": "device float*",
                    "lse": "device float*",
                },
            }
        },
    )
    ctx.capture_many(
        q3r,
        lambda: q3r._get_hydragen_decode_kernels(),
        prefix="hydragen_r1/",
        hot_path="Qwen3 rolling Hydragen D256 suffix",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "ROWS": "1"},
        buf_overrides=hyd_ov,
        stop_after=1,
    )


def _collect_fast_gpt_oss_kernels(ctx: _CollectorCtx) -> None:
    from fast_gpt_oss import kernels as gok

    go_ov = {
        "X": "const device bfloat16_t*",
        "W": "const device bfloat16_t*",
        "Params": "const device int*",
        "Out": "device half*",
        "OutF16": "device half*",
        "OutBF16": "device bfloat16_t*",
        "OutF32": "device float*",
        "QKV": "const device half*",
        "Pos": "const device int*",
        "Freqs": "const device float*",
        "MScale": "const device float*",
        "Q": "const device half*",
        "K": "const device half*",
        "V": "const device half*",
        "K_sys": "const device half*",
        "V_sys": "const device half*",
        "K_suf": "const device half*",
        "V_suf": "const device half*",
        "K_swa": "const device half*",
        "V_swa": "const device half*",
        "O_sys": "const device float*",
        "LSE_sys": "const device float*",
        "Sinks": "const device float*",
        "SufLens": "const device int*",
        "SwaInitLens": "const device int*",
        "Inds": "const device int*",
        "Scores": "const device float*",
        "NTokArr": "const device int*",
        "TokIdx": "const device int*",
        "SlotIdx": "const device int*",
        "RWeights": "const device float*",
        "HotMeta": "const device int*",
        "ColdMeta": "const device int*",
        "MetaCounts": "const device int*",
        "Wgu": "const device uint*",
        "Sgu": "const device uchar*",
        "Bgu": "const device half*",
        "Wd": "const device uint*",
        "Sd": "const device uchar*",
        "Bd": "const device half*",
        "MidOut": "const device half*",
        "YSlots": "const device half*",
        "H": "const device bfloat16_t*",
        "HOut": "device bfloat16_t*",
    }
    per_ov = {
        "yarn_rope_split_b": {"buf_overrides": {"Q": "device half*", "K": "device half*", "V": "device half*"}},
        "hydragen_p1_mma": {"buf_overrides": {"O_sys": "device half*", "LSE_sys": "device float*"}},
        "hydragen_p2_varlen": {"buf_overrides": {"O_sys": "const device half*", "LSE_sys": "const device float*"}},
        "moe_build_tiles": {
            "buf_overrides": {
                "TokIdx": "device int*",
                "SlotIdx": "device int*",
                "RWeights": "device float*",
                "HotMeta": "device int*",
                "ColdMeta": "device int*",
                "MetaCounts": "device int*",
            }
        },
        "moe_batch_gu_unified": {
            "buf_overrides": {"X": "const device half*", "MidOut": "device half*"},
            "precision_contract": _ACT_SAFE_CONTRACTS,
        },
        "moe_batch_dn_unified": {"buf_overrides": {"YSlots": "device half*"}},
    }
    ctx.capture_many(
        gok,
        lambda: gok.build_kernels(include_apple10_nax=False),
        hot_path="GPT-OSS 20B MoE/Hydragen/SWA",
        t_metal="half",
        buf_overrides=go_ov,
        per_name_overrides=per_ov,
    )
    # Also register Apple10 NAX kernels from GPT-OSS (skipped cleanly on Apple9)
    nax_common_ov = {
        **go_ov,
        "Params": "const device uint*",
        "Inds": "const device uint*",
        "Scores": "const device float*",
        "TokIdx": "const device uint*",
        "SlotIdx": "const device uint*",
        "RWeights": "const device float*",
        "TileMeta": "const device uint*",
        "TileCount": "const device uint*",
        "X": "const device bfloat*",
        "Wgu": "const device uint*",
        "Sgu": "const device uchar*",
        "Bgu": "const device half*",
        "Wdn": "const device uint*",
        "Sdn": "const device uchar*",
        "Bdn": "const device half*",
        "MidOut": "const device bfloat*",
        "YSlots": "device float*",
    }
    nax_per_ov: dict[str, dict[str, Any]] = {
        "hydragen_p1_nax": {
            "t_metal": "half",
            "buf_overrides": {
                "Q": "const device half*",
                "K_sys": "const device half*",
                "V_sys": "const device half*",
                "Params": "const device uint*",
                "O_sys": "device half*",
                "LSE_sys": "device float*",
            },
        },
        "moe_build_nax_tiles": {
            "t_metal": "uint",
            "buf_overrides": {
                "Inds": "const device uint*",
                "Scores": "const device float*",
                "Params": "const device uint*",
                "TokIdx": "device uint*",
                "SlotIdx": "device uint*",
                "RWeights": "device float*",
                "TileMeta": "device uint*",
                "TileCount": "device uint*",
            },
        },
        "moe_gu_swiglu_nax_bm32_bn16": {
            "t_metal": "bfloat",
            "buf_overrides": {"MidOut": "device bfloat*"},
            "precision_contract": _ACT_SAFE_CONTRACTS,
        },
        "moe_gu_swiglu_nax_bm64_bn32": {
            "t_metal": "bfloat",
            "buf_overrides": {"MidOut": "device bfloat*"},
            "precision_contract": _ACT_SAFE_CONTRACTS,
        },
        "moe_dn_nax_bm32": {
            "t_metal": "bfloat",
            "buf_overrides": {"MidOut": "const device bfloat*", "YSlots": "device float*"},
        },
        "moe_dn_nax_bm64": {
            "t_metal": "bfloat",
            "buf_overrides": {"MidOut": "const device bfloat*", "YSlots": "device float*"},
        },
    }
    saved_nax = _snapshot_and_clear_module_caches(gok)
    try:
        all_nax = _capture_kernels(lambda: gok.build_kernels(include_apple10_nax=True))
        for suffix, spec in (
            ("_xort_l12", gok.KernelSpec(uniform_xort_l12=True)),
            ("_xort3_l12", gok.KernelSpec(uniform_xort3_l12=True)),
            ("_mixed_xort32_l12", gok.KernelSpec(mixed_xort32_l12=True)),
        ):
            packed = _capture_kernels(lambda spec=spec: gok.build_kernels(spec, include_apple10_nax=True))
            all_nax.extend(rec for rec in packed if rec["name"].endswith(suffix))
        e128_nax = _capture_kernels(
            lambda: gok.build_kernels(gok.KernelSpec(num_local_experts=128), include_apple10_nax=True)
        )
        for rec in e128_nax:
            if rec["name"] == "moe_build_nax_tiles":
                rec_e128 = dict(rec)
                rec_e128["name"] = "moe_build_nax_tiles_e128"
                all_nax.append(rec_e128)
    finally:
        _restore_and_scrub_module(gok, saved_nax)
    base_names = {s.label for s in ctx.specs}
    for rec in all_nax:
        nm = str(rec["name"])
        if nm not in base_names:
            base = (
                nm.removesuffix("_mixed_xort32_l12")
                .removesuffix("_xort_l12")
                .removesuffix("_xort3_l12")
                .removesuffix("_e128")
            )
            extra = nax_per_ov.get(base, {})
            eff_ov = dict(nax_common_ov)
            eff_ov.update(extra.get("buf_overrides", {}))
            if base != nm and not nm.endswith("_e128"):
                eff_ov.update({
                    "X": "const device half*",
                    "Sgu": "const device uint*", "Sdn": "const device uint*",
                    "Bgu": "const device bfloat*", "Bdn": "const device bfloat*",
                    "MidOut": "device half*" if nm.startswith("moe_gu") else "const device half*",
                })
            if nm.endswith("_xort3_l12"):
                eff_ov["Pal3"] = "const device half*"
            elif nm.endswith("_mixed_xort32_l12"):
                eff_ov.update({
                    "WguHot": "const device uint*",
                    "SguHot": "const device uint*",
                    "WguCold": "const device uint*",
                    "SguCold": "const device uint*",
                    "WdnHot": "const device uint*",
                    "SdnHot": "const device uint*",
                    "WdnCold": "const device uint*",
                    "SdnCold": "const device uint*",
                    "Nhot": "const device uint*",
                    "Pal3": "const device half*",
                    "Pal2": "const device half*",
                })
            ctx.add_captured(
                nm,
                rec,
                hot_path="GPT-OSS Apple10 NAX",
                t_metal=str(extra.get("t_metal", "bfloat")),
                buf_overrides=eff_ov,
                min_gpu_generation="apple10",
                requires_metal4=True,
                precision_contract=extra.get("precision_contract"),
            )


def _collect_fast_bge_small_gpu(ctx: _CollectorCtx) -> None:
    from fast_bge_small import gpu as bg

    bge_path = ctx.repo_root / "packages" / "fast-bge-small" / "src" / "fast_bge_small" / "gpu.py"
    recs = _capture_module_import_kernels("fast_bge_small.gpu", bge_path)
    ov_map: dict[str, dict[str, str]] = {
        "bge_embed_packed_ln_f16": {
            "tok_ids": "const device int*",
            "pos_ids": "const device int*",
            "W_wt0": "const device half*",
            "W_pos": "const device half*",
            "W_ln": "const device half*",
            "B_ln": "const device half*",
            "Y": "device half*",
        },
        "bge_fast_ln_384_f16": {"X": "const device half*", "W": "const device half*", "B": "const device half*", "Y": "device half*"},
        "bge_final_ln_l2_f32": {"X": "const device half*", "W": "const device half*", "B": "const device half*", "Y": "device float*"},
        "bge_varlen_fa32_d32_opt": {"QKV": "const device half*", "tiles": "const device int*", "Out": "device half*"},
        "bge_cls_attn_d32_f16": {"Q_cls": "const device half*", "KV": "const device half*", "doc_bounds": "const device int*", "Out": "device half*"},
    }
    seen_bge: set[str] = set()
    for rec in recs:
        nm = str(rec["name"])
        # On Apple10 hosts, module import also instantiates `_FA32_MPP_32x64_KERNEL`;
        # skip it here because we explicitly capture it below with Apple10 caps & exact overrides.
        if nm == "bge_varlen_fa32_mpp_32x64" or nm in seen_bge:
            continue
        seen_bge.add(nm)
        is_mpp = "mpp" in nm or "<MetalPerformancePrimitives/" in str(rec.get("header", ""))
        ctx.add_captured(
            nm,
            rec,
            hot_path="BGE-small packed GPU encoder",
            t_metal="half",
            buf_overrides=ov_map.get(nm, {"A": "const device half*", "B": "const device half*", "Bias": "const device half*", "Res": "const device half*", "C": "device half*"}),
            requires_metal4=is_mpp,
        )
    # Apple10 NAX FA32 MPP kernel
    ctx.capture_one(
        "bge_varlen_fa32_mpp_32x64",
        bg,
        lambda: bg._build_fa32_mpp_32x64_kernel(caps={"metal4": True, "apple10": True, "macos_version": (26, 6)}),
        hot_path="BGE-small Apple10 NAX FA32 MPP",
        t_metal="half",
        buf_overrides={"QKV": "const device half*", "tiles": "const device int*", "Out": "device half*"},
        min_gpu_generation="apple10",
        requires_metal4=True,
    )


def _collect_fast_embeddinggemma_2_gpu(ctx: _CollectorCtx) -> None:
    eg_path = ctx.repo_root / "packages" / "fast-embeddinggemma-2" / "src" / "fast_embeddinggemma_2" / "gpu.py"
    recs = _capture_module_import_kernels("fast_embeddinggemma_2.gpu", eg_path)
    ov_common = {
        "A": "const device half*",
        "B": "const device half*",
        "PLI": "const device half*",
        "QKV": "const device half*",
        "Wq": "const device half*",
        "Wk": "const device half*",
        "C": "const device half*",
        "S": "const device half*",
        "Q": "device half*",
        "K": "device half*",
        "V": "device half*",
        "H": "const device half*",
        "Sub": "const device half*",
        "W_post": "const device half*",
        "W_next": "const device half*",
        "Scalar": "const device half*",
        "Y_res": "device half*",
        "Y_norm": "device half*",
        "Ho": "const device half*",
        "SegStarts": "const device int*",
        "SegLens": "const device int*",
        "Out": "device float*",
    }
    seen_eg: set[str] = set()
    for rec in recs:
        nm = str(rec["name"])
        if nm in seen_eg:
            continue
        seen_eg.add(nm)
        is_mpp = "<MetalPerformancePrimitives/" in str(rec.get("header", ""))
        ov = dict(ov_common)
        if "C" in rec.get("output_names", ()):
            ov["C"] = "device half*"
        ctx.add_captured(
            nm,
            rec,
            hot_path="EmbeddingGemma-2 GPU encoder",
            t_metal="half",
            buf_overrides=ov,
            requires_metal4=is_mpp,
            precision_contract=(
                _ACT_GEGLU_CONTRACTS
                if nm in ("emb2_geglu64", "emb2_pg64", "emb2_geglu_tanh64", "emb2_pg_tanh64")
                else None
            ),
        )


def _collect_fast_decision_models_kev_mlx(ctx: _CollectorCtx) -> None:
    from fast_decision_models import kev_mlx as km

    # Pre-import `fast_shared.gdn_kernels` OUTSIDE the capture monkeypatch so its
    # module-level kernels are initialized normally instead of triggering `stop_after=1`
    # before `_build_qwen35_backbone` reaches `kev_gated_delta_step_packed_btree`.
    km._get_gdn_kernels_mod()

    ctx.capture_one(
        "kev_gated_delta_step_packed_btree",
        km,
        lambda: km._build_qwen35_backbone({}, {}),
        hot_path="Kev-0.8B packed B-tree GDN",
        t_metal="bfloat16_t",
        template_defs={
            "InT": "bfloat16_t",
            "StT": "float",
            "Hv": "16",
            "Hk": "8",
            "Dk": "128",
            "Dv": "128",
            "WriteState": "true",
        },
        buf_overrides={
            "q": "const device bfloat16_t*",
            "k": "const device bfloat16_t*",
            "v": "const device bfloat16_t*",
            "g": "const device float*",
            "beta": "const device bfloat16_t*",
            "state_in": "const device float*",
            "owner_idx": "const device int*",
            "T": "const constant int&",
            "y": "device bfloat16_t*",
            "acc_f32": "device float*",
        },
        stop_after=1,
        expected_name="kev_gated_delta_step_packed_btree",
    )


def _collect_fast_shared_sparse_kv(ctx: _CollectorCtx) -> None:
    from fast_shared.sparse_kv import SPARSE_SCATTER_MSL_SOURCE  # noqa: PLC0415

    # Compiled directly via `mx::metal::Device::get_library` (not `mx.fast.metal_kernel`),
    # so MLX never rewrites `device const` inputs to `const constant` (the scatter kernels
    # perform vectorized `device const ushort4*` loads on those buffers).
    for fn_name, hot_path in (
        ("skv_ext_scatter_prefill_u16_v4", "Sparse KV prefill scatter"),
        ("skv_ext_scatter_decode_u16_v4", "Sparse KV decode scatter"),
        ("skv_ext_copy_pages_u64", "Sparse KV CoW page copy"),
        ("skv_ext_zero_pages_u64", "Sparse KV unfenced page zero"),
    ):
        ctx._append_spec(
            KernelAuditSpec(
                key=f"{ctx.module}::{fn_name}",
                package=ctx.package,
                module=ctx.module,
                label=fn_name,
                raw_msl=SPARSE_SCATTER_MSL_SOURCE,
                func_name=fn_name,
                check_const_device=False,
                hot_path=hot_path,
            )
        )


def _collect_fast_shared_sub2_moe(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import sub2_moe_metal as s2

    for codec, meta_ty, tag_pfx, codec_desc in (
        (s2.SUB2_CODEC_E8CW_1500, "const device uchar*", "e8cw15", "E8CW-1.500b_ufp8_rms 1.5625bpw"),
        (s2.SUB2_CODEC_XORT1_L8, "const device ushort*", "xort1_l8", "xort1_L8_ufp8_rms 1.125bpw"),
    ):
        for is_gather in (False, True):
            mode_tag = "gather" if is_gather else "dense"
            ov: dict[str, str] = {
                "packed": "const device uint*",
                "meta": meta_ty,
                "params": "const device uint*",
            }
            if is_gather:
                ov["lhs_indices"] = "const device uint*"
                ov["rhs_indices"] = "const device uint*"
            pred_opts = (False, True) if is_gather else (False,)
            for pred_c in pred_opts:
                pred_lbl = "_pred" if pred_c else ""
                pred_desc = " predicated-cold" if pred_c else ""
                for kl in (8, 16):
                    for k_al in (True, False):
                        for dtag, tm in (("bf16", "bfloat16_t"), ("f16", "half")):
                            ctx.capture_one(
                                f"sub2_{tag_pfx}_qmv_{mode_tag}{pred_lbl}_kl{kl}_al{int(k_al)}_{dtag}",
                                s2,
                                lambda codec=codec, is_gather=is_gather, kl=kl, k_al=k_al, dtag=dtag, pred_c=pred_c: s2._get_sub2_qmv_kernel(
                                    mx,
                                    codec=codec,
                                    is_gather=is_gather,
                                    k_lanes=kl,
                                    k_aligned=k_al,
                                    dtype_tag=dtag,
                                    predicated_cold=pred_c,
                                ),
                                hot_path=f"{codec_desc} 2 KiB half4 TG-LUT QMV{pred_desc} ({mode_tag}, {'fs-3qcz' if pred_c else 'fs-bddb'})",
                                t_metal=tm,
                                buf_overrides=ov,
                            )
                    # Direct half -> bfloat16 output specialization used after FWHT-128 on BF16 activations (K_eff % 128 == 0)
                    ov_f16_bf16 = dict(ov)
                    ov_f16_bf16["out"] = "device bfloat16_t*"
                    ctx.capture_one(
                        f"sub2_{tag_pfx}_qmv_{mode_tag}{pred_lbl}_kl{kl}_al1_f16_to_bf16",
                        s2,
                        lambda codec=codec, is_gather=is_gather, kl=kl, pred_c=pred_c: s2._get_sub2_qmv_kernel(
                            mx,
                            codec=codec,
                            is_gather=is_gather,
                            k_lanes=kl,
                            k_aligned=True,
                            dtype_tag="f16",
                            out_dtype_tag="bf16",
                            predicated_cold=pred_c,
                        ),
                        hot_path=f"{codec_desc} 2 KiB half4 TG-LUT QMV{pred_desc} f16->bf16 ({mode_tag}, {'fs-3qcz' if pred_c else 'fs-bddb'})",
                        t_metal="half",
                        template_defs={"OutT": "bfloat16_t"},
                        buf_overrides=ov_f16_bf16,
                    )
                    # fs-71y7: compile-time k_has_tail=False (t0) QMV (omits tail loop completely)
                    for dtag, tm in (("bf16", "bfloat16_t"), ("f16", "half")):
                        ctx.capture_one(
                            f"sub2_{tag_pfx}_qmv_{mode_tag}{pred_lbl}_kl{kl}_al1_t0_{dtag}",
                            s2,
                            lambda codec=codec, is_gather=is_gather, kl=kl, dtag=dtag, pred_c=pred_c: s2._get_sub2_qmv_kernel(
                                mx,
                                codec=codec,
                                is_gather=is_gather,
                                k_lanes=kl,
                                k_aligned=True,
                                dtype_tag=dtag,
                                predicated_cold=pred_c,
                                k_has_tail=False,
                            ),
                            hot_path=f"{codec_desc} t0 zero-tail QMV{pred_desc} ({mode_tag}, fs-71y7)",
                            t_metal=tm,
                            buf_overrides=ov,
                        )
                    ctx.capture_one(
                        f"sub2_{tag_pfx}_qmv_{mode_tag}{pred_lbl}_kl{kl}_al1_t0_f16_to_bf16",
                        s2,
                        lambda codec=codec, is_gather=is_gather, kl=kl, pred_c=pred_c: s2._get_sub2_qmv_kernel(
                            mx,
                            codec=codec,
                            is_gather=is_gather,
                            k_lanes=kl,
                            k_aligned=True,
                            dtype_tag="f16",
                            out_dtype_tag="bf16",
                            predicated_cold=pred_c,
                            k_has_tail=False,
                        ),
                        hot_path=f"{codec_desc} t0 zero-tail QMV{pred_desc} f16->bf16 ({mode_tag}, fs-71y7)",
                        t_metal="half",
                        template_defs={"OutT": "bfloat16_t"},
                        buf_overrides=ov_f16_bf16,
                    )
                    if not pred_c:
                        ctx.capture_one(
                            f"sub2_{tag_pfx}_qmv_{mode_tag}_kl{kl}_al0_f16_to_bf16",
                            s2,
                            lambda codec=codec, is_gather=is_gather, kl=kl: s2._get_sub2_qmv_kernel(
                                mx,
                                codec=codec,
                                is_gather=is_gather,
                                k_lanes=kl,
                                k_aligned=False,
                                dtype_tag="f16",
                                out_dtype_tag="bf16",
                                k_has_tail=True,
                            ),
                            hot_path=f"{codec_desc} t1_shx al0 QMV f16->bf16 ({mode_tag}, fs-71y7)",
                            t_metal="half",
                            template_defs={"OutT": "bfloat16_t"},
                            buf_overrides=ov_f16_bf16,
                        )
                    # fs-71y7 Item 4: compile-time specialized fused GU + SwiGLU/GeGLU (rn_pairs=2, tg_simds=4)
                    # Exhaustive coverage across both split/interleaved layouts, dense/gather/pred modes,
                    # kl in {8, 16}, al1_t0/al1_t1/al0_t1, and bf16/f16/f16_to_bf16.
                    for act in ("swiglu", "geglu"):
                        sub2_act_contract = _ACT_GEGLU_CONTRACTS if act == "geglu" else _ACT_SAFE_CONTRACTS
                        for gu_lay, lay_tag in (("split", "sp"), ("interleaved", "il")):
                            for k_has_tail in (False, True):
                                ttag = "t1" if k_has_tail else "t0"
                                ctx.capture_one(
                                    f"sub2_{tag_pfx}_fgu_{act}_{lay_tag}_{mode_tag}{pred_lbl}_kl{kl}_al1_{ttag}_f16_to_bf16",
                                    s2,
                                    lambda codec=codec, act=act, gu_lay=gu_lay, is_gather=is_gather, kl=kl, pred_c=pred_c, k_has_tail=k_has_tail: s2._get_sub2_fused_gu_act_kernel(
                                        mx,
                                        codec=codec,
                                        act=act,
                                        gu_layout=gu_lay,
                                        is_gather=is_gather,
                                        k_lanes=kl,
                                        k_aligned=True,
                                        dtype_tag="f16",
                                        out_dtype_tag="bf16",
                                        rn_pairs=2,
                                        tg_simds=4,
                                        predicated_cold=pred_c,
                                        k_has_tail=k_has_tail,
                                    ),
                                    hot_path=f"{codec_desc} fused GU+{act} {gu_lay} {ttag}{pred_desc} ({mode_tag}, fs-71y7)",
                                    t_metal="half",
                                    template_defs={"OutT": "bfloat16_t"},
                                    buf_overrides=ov_f16_bf16,
                                    precision_contract=sub2_act_contract,
                                )
                                for dtag, tm in (("bf16", "bfloat16_t"), ("f16", "half")):
                                    ctx.capture_one(
                                        f"sub2_{tag_pfx}_fgu_{act}_{lay_tag}_{mode_tag}{pred_lbl}_kl{kl}_al1_{ttag}_{dtag}",
                                        s2,
                                        lambda codec=codec, act=act, gu_lay=gu_lay, is_gather=is_gather, kl=kl, pred_c=pred_c, k_has_tail=k_has_tail, dtag=dtag: s2._get_sub2_fused_gu_act_kernel(
                                            mx,
                                            codec=codec,
                                            act=act,
                                            gu_layout=gu_lay,
                                            is_gather=is_gather,
                                            k_lanes=kl,
                                            k_aligned=True,
                                            dtype_tag=dtag,
                                            rn_pairs=2,
                                            tg_simds=4,
                                            predicated_cold=pred_c,
                                            k_has_tail=k_has_tail,
                                        ),
                                        hot_path=f"{codec_desc} fused GU+{act} {gu_lay} al1 {ttag}{pred_desc} ({mode_tag}, fs-71y7)",
                                        t_metal=tm,
                                        buf_overrides=ov,
                                        precision_contract=sub2_act_contract,
                                    )
                            for dtag, tm in (("bf16", "bfloat16_t"), ("f16", "half")):
                                ctx.capture_one(
                                    f"sub2_{tag_pfx}_fgu_{act}_{lay_tag}_{mode_tag}{pred_lbl}_kl{kl}_al0_t1_{dtag}",
                                    s2,
                                    lambda codec=codec, act=act, gu_lay=gu_lay, is_gather=is_gather, kl=kl, pred_c=pred_c, dtag=dtag: s2._get_sub2_fused_gu_act_kernel(
                                        mx,
                                        codec=codec,
                                        act=act,
                                        gu_layout=gu_lay,
                                        is_gather=is_gather,
                                        k_lanes=kl,
                                        k_aligned=False,
                                        dtype_tag=dtag,
                                        rn_pairs=2,
                                        tg_simds=4,
                                        predicated_cold=pred_c,
                                        k_has_tail=True,
                                    ),
                                    hot_path=f"{codec_desc} fused GU+{act} {gu_lay} al0 t1_shx{pred_desc} ({mode_tag}, fs-71y7)",
                                    t_metal=tm,
                                    buf_overrides=ov,
                                    precision_contract=sub2_act_contract,
                                )
        for dtag, tm in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
            ctx.capture_one(
                f"sub2_{tag_pfx}_dequant_{dtag}",
                s2,
                lambda codec=codec, dtag=dtag: s2._get_sub2_dequant_kernel(
                    mx, codec=codec, dtype_tag=dtag
                ),
                hot_path=f"{codec_desc} decoupled tile dequant (fs-bddb)",
                t_metal=tm,
                template_defs={"OutT": tm},
                buf_overrides={
                    "packed": "const device uint*",
                    "meta": meta_ty,
                    "params": "const device uint*",
                    "out": f"device {tm}*",
                },
            )
    for k_al in (True, False):
        for pred_f in (False, True):
            pred_lbl = "pred_" if pred_f else ""
            fwht_ov = (
                {"rhs_indices": "const device uint*", "params": "const device uint*"}
                if pred_f
                else {"params": "const device uint*"}
            )
            fwht_dtags = (("bf16", "bfloat16_t"), ("f16", "half")) if pred_f else (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float"))
            for dtag, tm in fwht_dtags:
                ctx.capture_one(
                    f"sub2_fwht128_{pred_lbl}al{int(k_al)}_{dtag}",
                    s2,
                    lambda k_al=k_al, dtag=dtag, pred_f=pred_f: s2._get_fwht128_kernel(
                        mx, k_aligned=k_al, dtype_tag=dtag, predicated_cold=pred_f
                    ),
                    hot_path=f"Sub-2b SIMD butterfly FWHT-128 ({'fs-3qcz' if pred_f else 'fs-bddb'})",
                    t_metal=tm,
                    buf_overrides=fwht_ov,
                )
            ctx.capture_one(
                f"sub2_fwht128_{pred_lbl}al{int(k_al)}_bf16_to_f16",
                s2,
                lambda k_al=k_al, pred_f=pred_f: s2._get_fwht128_kernel(
                    mx, k_aligned=k_al, dtype_tag="bf16", out_dtype_tag="f16", predicated_cold=pred_f
                ),
                hot_path=f"Sub-2b SIMD butterfly FWHT-128 bf16->f16 ({'fs-3qcz' if pred_f else 'fs-bddb'})",
                t_metal="bfloat16_t",
                template_defs={"OutT": "half"},
                buf_overrides={**fwht_ov, "out": "device half*"},
            )
    ctx.capture_one(
        "sub2_pack_e8cw15_ufp8",
        s2,
        lambda: s2._get_sub2_pack_kernel(mx, codec=s2.SUB2_CODEC_E8CW_1500),
        hot_path="E8CW-1.500b_ufp8_rms GPU CVP packer (fs-bddb)",
        t_metal="float",
        buf_overrides={
            "w_rot": "const device float*",
            "params": "const device uint*",
            "packed_out": "device uint*",
            "meta_out": "device uchar*",
        },
    )
    ctx.capture_one(
        "sub2_pack_xort1_l8_ufp8",
        s2,
        lambda: s2._get_sub2_pack_kernel(mx, codec=s2.SUB2_CODEC_XORT1_L8),
        hot_path="xort1_L8_ufp8_rms GPU Viterbi packer (fs-bddb)",
        t_metal="float",
        buf_overrides={
            "w_rot": "const device float*",
            "params": "const device uint*",
            "packed_out": "device uint*",
            "meta_out": "device ushort*",
        },
    )


def _collect_fast_shared_rht_fused_metal(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import rht_fused_metal as rfm

    for name, cfg in rfm.FITQ_SYAV_CONFIGS.items():
        for layout in ("4sg_128t", "8sg_256t"):
            for out_t, dt_tag in (("bfloat16_t", "bf16"), ("float", "f32")):
                ctx.capture_one(
                    f"rht_fused_dense_{name}_{layout}_{dt_tag}",
                    rfm,
                    lambda cfg=cfg, layout=layout, out_t=out_t, dt_tag=dt_tag: rfm._get_dense_rht128_kernel(
                        mx, cfg, layout=layout, in_tag="bf16", out_m=out_t, out_tag=dt_tag
                    ),
                    hot_path=f"Dense FITQ SyAv {name} RHT-128 epilogue ({layout})",
                    t_metal=out_t,
                    buf_overrides={
                        "x": "const device bfloat16_t*",
                        "streams": "const device uint*",
                        "s_row": "const device half*",
                        "out_sign_bits": "const device uint*",
                        "params": "const device uint*",
                        "y": f"device {out_t}*",
                    },
                    precision_contract=rfm._BASE_PRECISION_CONTRACTS,
                )
                for per_exp_x, x_tag in ((False, "sx"), (True, "px")):
                    if dt_tag == "f32" and per_exp_x:
                        continue
                    ctx.capture_one(
                        f"rht_fused_moe_{name}_{layout}_{x_tag}_{dt_tag}",
                        rfm,
                        lambda cfg=cfg, layout=layout, per_exp_x=per_exp_x, out_t=out_t, dt_tag=dt_tag: rfm._get_moe_rht128_kernel(
                            mx,
                            cfg,
                            layout=layout,
                            per_expert_x=per_exp_x,
                            in_tag="bf16",
                            out_m=out_t,
                            out_tag=dt_tag,
                        ),
                        hot_path=f"MoE FITQ SyAv {name} RHT-128 epilogue ({layout}, {x_tag})",
                        t_metal=out_t,
                        buf_overrides={
                            "x": "const device bfloat16_t*",
                            "streams": "const device uint*",
                            "s_row": "const device half*",
                            "expert_ids": "const device uint*",
                            "out_sign_bits": "const device uint*",
                            "params": "const device uint*",
                            "y": f"device {out_t}*",
                        },
                        precision_contract=rfm._BASE_PRECISION_CONTRACTS,
                    )
        for per_exp_x, out_t, tag in (
            (True, "float", "dn_f32"),
            (True, "bfloat16_t", "dn_bf16"),
            (False, "float", "sx_f32"),
            (False, "bfloat16_t", "sx_bf16"),
        ):
            ctx.capture_one(
                f"rht_fused_moe_raw16_{name}_{tag}",
                rfm,
                lambda cfg=cfg, per_exp_x=per_exp_x, out_t=out_t, tag=tag: rfm._get_moe_raw16_kernel(
                    mx, cfg, per_expert_x=per_exp_x, in_tag="bf16", out_m=out_t, out_tag=tag
                ),
                hot_path=f"Design 2B MoE raw16 {name} ({tag})",
                t_metal=out_t,
                buf_overrides={
                    "x": "const device bfloat16_t*",
                    "streams": "const device uint*",
                    "s_row": "const device half*",
                    "expert_ids": "const device uint*",
                    "params": "const device uint*",
                    "y": f"device {out_t}*",
                },
                precision_contract=rfm._BASE_PRECISION_CONTRACTS,
            )

    for in_t, in_tag, out_t, dt_tag in (
        ("float", "f32", "bfloat16_t", "bf16"),
        ("float", "f32", "float", "f32"),
        ("bfloat16_t", "bf16", "bfloat16_t", "bf16"),
    ):
        key_suffix = dt_tag if in_tag == "f32" else f"{in_tag}_{dt_tag}"
        ctx.capture_one(
            f"rht_fused_combine_rht128_{key_suffix}",
            rfm,
            lambda in_tag=in_tag, out_t=out_t, dt_tag=dt_tag: rfm._get_combine_rht128_kernel(
                mx, in_tag=in_tag, w_tag="f32", out_m=out_t, out_tag=dt_tag
            ),
            hot_path=f"Design 2B codec-agnostic MoE combine_rht128 ({key_suffix})",
            t_metal=out_t,
            buf_overrides={
                "y_rot": f"const device {in_t}*",
                "weights": "const device float*",
                "out_sign_bits": "const device uint*",
                "params": "const device uint*",
                "y": f"device {out_t}*",
            },
            precision_contract=rfm._BASE_PRECISION_CONTRACTS,
        )

    for act in rfm.VALID_RHT_ACTS:
        for blk in rfm.VALID_RIN_BLOCK_SIZES:
            for out_t, dt_tag in (("bfloat16_t", "bf16"), ("float", "f32")):
                ctx.capture_one(
                    f"rht_fused_act_{act}_rin{blk}_{dt_tag}",
                    rfm,
                    lambda act=act, blk=blk, out_t=out_t, dt_tag=dt_tag: rfm._get_batched_act_rin_kernel(
                        mx, act=act, block_size=blk, in_tag="bf16", out_m=out_t, out_tag=dt_tag
                    ),
                    hot_path=f"Batched MoE Act({act}) + R_in({blk})",
                    t_metal=out_t,
                    buf_overrides={
                        "x_in": "const device bfloat16_t*",
                        "sign_bits": "const device uint*",
                        "expert_ids": "const device uint*",
                        "params": "const device uint*",
                        "x_out": f"device {out_t}*",
                    },
                    precision_contract=rfm._ACT_PRECISION_CONTRACTS,
                )


def _collect_fast_shared_split_trellis_metal(ctx: _CollectorCtx) -> None:
    from fast_shared import split_trellis_metal as stm

    for name in sorted(stm.SPLIT_TRELLIS_CFGS.keys()):
        ctx.capture_one(
            f"split_trellis_{name}_qmv_bf16",
            stm,
            lambda name=name: stm.get_qmv_kernel(name, fuse_rht_out128=False, x_type="bfloat16_t"),
            hot_path=f"Apple10 {name} M=1 QMV",
            min_gpu_generation="apple10",
            buf_overrides={
                "x": "const device bfloat16_t*",
                "streams": "const device uint*",
                "s_row": "const device half*",
                "params": "const device uint*",
                "y": "device bfloat16_t*",
            },
        )
        ctx.capture_one(
            f"split_trellis_{name}_qmv_rht128_bf16",
            stm,
            lambda name=name: stm.get_qmv_kernel(name, fuse_rht_out128=True, x_type="bfloat16_t"),
            hot_path=f"Apple10 {name} M=1 QMV + epilogue R_out^T(128)",
            min_gpu_generation="apple10",
            buf_overrides={
                "x": "const device bfloat16_t*",
                "streams": "const device uint*",
                "s_row": "const device half*",
                "out_signs": "const device uint*",
                "params": "const device uint*",
                "y": "device bfloat16_t*",
            },
        )
        for deq_t, deq_tag in (("bfloat16_t", "bf16"), ("float", "f32")):
            ctx.capture_one(
                f"split_trellis_{name}_dequant_{deq_tag}",
                stm,
                lambda name=name, deq_t=deq_t: stm.get_dequant_kernel(name, out_type=deq_t),
                hot_path=f"Apple10 {name} tile dequant ({deq_tag})",
                min_gpu_generation="apple10",
                buf_overrides={
                    "streams": "const device uint*",
                    "s_row": "const device half*",
                    "params": "const device uint*",
                    "out": f"device {deq_t}*",
                },
            )
        for bk in (256, 512):
            ctx.capture_one(
                f"split_trellis_{name}_enc_k{bk}",
                stm,
                lambda name=name, bk=bk: stm.get_encoder_kernel(name, beam_k=bk),
                hot_path=f"Apple10 {name} offline 2-pass tail-biting encoder (K={bk})",
                min_gpu_generation="apple10",
                is_hot_path=False,
                buf_overrides={
                    "z_in": "const device float*",
                    "params": "const device uint*",
                    "out_streams": "device uint*",
                    "hist_scratch": "device uint*",
                },
            )

    ctx.capture_one(
        "split_trellis_quant_act_i8_row_bf16",
        stm,
        lambda: stm._get_quant_act_i8_row_kernel(),
        hot_path="Apple10 t4_q3 A8 activation row quantizer",
        min_gpu_generation="apple10",
        buf_overrides={
            "x": "const device bfloat16_t*",
            "params": "const device uint*",
            "x_q": "device int8_t*",
            "x_meta": "device float*",
        },
    )
    ctx.capture_one(
        "split_trellis_fused_rht4096_quant_i8_bf16",
        stm,
        lambda: stm._get_fused_rht4096_quant_i8_kernel(),
        hot_path="Apple10 t4_q3 fused RHT-4096 + A8 quantizer",
        min_gpu_generation="apple10",
        buf_overrides={
            "x_in": "const device bfloat16_t*",
            "sign_bits": "const device uint*",
            "params": "const device uint*",
            "x_q": "device int8_t*",
            "x_meta": "device float*",
        },
    )
    for tm in (16, 32, 64):
        ctx.capture_one(
            f"split_trellis_t4_q3_mpp_i8_tm{tm}_bf16",
            stm,
            lambda tm=tm: stm._get_t4_mpp_kernel(k=4096, n=12288, tm=tm),
            hot_path=f"Apple10 NAX t4_q3 Direct-INT8 MPP::matmul2d (TM={tm})",
            min_gpu_generation="apple10",
            requires_metal4=True,
            t_metal="bfloat",
            buf_overrides={
                "x_q": "const device int8_t*",
                "x_meta": "const device float*",
                "streams": "const device uint*",
                "s_row": "const device half*",
                "out": "device bfloat*",
            },
        )


ModuleCollector = Callable[[_CollectorCtx], None]

# Canonical mapping of every Metal kernel module across packages/*/src/ -> (package_name, collector)
MODULE_COLLECTORS: dict[str, tuple[str, ModuleCollector]] = {
    "fast_bge_small.gpu": ("fast-bge-small", _collect_fast_bge_small_gpu),
    "fast_decision_models.kev_mlx": ("fast-decision-models", _collect_fast_decision_models_kev_mlx),
    "fast_embeddinggemma_2.gpu": ("fast-embeddinggemma-2", _collect_fast_embeddinggemma_2_gpu),
    "fast_gemma4.block_isolated": ("fast-gemma4", _collect_fast_gemma4_block_isolated),
    "fast_gemma4.kernels": ("fast-gemma4", _collect_fast_gemma4_kernels),
    "fast_gpt_oss.kernels": ("fast-gpt-oss", _collect_fast_gpt_oss_kernels),
    "fast_pplx.gpu": ("fast-pplx", _collect_fast_pplx_gpu),
    "fast_qwen3.rolling": ("fast-qwen3", _collect_fast_qwen3_rolling),
    "fast_qwen4._decode_kernels": ("fast-qwen4", _collect_fast_qwen4_decode_kernels),
    "fast_qwen4._head": ("fast-qwen4", _collect_fast_qwen4_head),
    "fast_qwen4._qsa_indexer_metal": ("fast-qwen4", _collect_fast_qwen4_qsa_indexer_metal),
    "fast_qwen4._qsa_prefill": ("fast-qwen4", _collect_fast_qwen4_qsa_prefill),
    "fast_qwen4.ple": ("fast-qwen4", _collect_fast_qwen4_ple),
    "fast_qwen4.qsa": ("fast-qwen4", _collect_fast_qwen4_qsa),
    "fast_shared._kv_decode_metal": ("fast-shared", _collect_fast_shared_kv_decode_metal),
    "fast_shared.argmax": ("fast-shared", _collect_fast_shared_argmax),
    "fast_shared.chunked_head": ("fast-shared", _collect_fast_shared_chunked_head),
    "fast_shared.e8_lattice": ("fast-shared", _collect_fast_shared_e8_lattice),
    "fast_shared.exact_linear_kernels": ("fast-shared", _collect_fast_shared_exact_linear_kernels),
    "fast_shared.gdn_kernels": ("fast-shared", _collect_fast_shared_gdn_kernels),
    "fast_shared.kv_ood_gate": ("fast-shared", _collect_fast_shared_kv_ood_gate),
    "fast_shared.kv_quant": ("fast-shared", _collect_fast_shared_kv_quant),
    "fast_shared.kv_sketch": ("fast-shared", _collect_fast_shared_kv_sketch),
    "fast_shared.l5_d8": ("fast-shared", _collect_fast_shared_l5_d8),
    "fast_shared.l5_metal": ("fast-shared", _collect_fast_shared_l5_metal),
    "fast_shared.metal_mpp": ("fast-shared", _collect_fast_shared_metal_mpp),
    "fast_shared.splitzip": ("fast-shared", _collect_fast_shared_splitzip),
    "fast_shared.metal_mpp_bf16": ("fast-shared", _collect_fast_shared_metal_mpp_bf16),
    "fast_shared.metal_mpp_int8": ("fast-shared", _collect_fast_shared_metal_mpp_int8),
    "fast_shared.moe_qmv_metal": ("fast-shared", _collect_fast_shared_moe_qmv_metal),
    "fast_shared.moe_router_metal": ("fast-shared", _collect_fast_shared_moe_router_metal),
    "fast_shared.moe_xort_mixed_metal": ("fast-shared", _collect_fast_shared_moe_xort_mixed_metal),
    "fast_shared.qsa_indexer_32b": ("fast-shared", _collect_fast_shared_qsa_indexer_32b),
    "fast_shared.rht_fused_metal": ("fast-shared", _collect_fast_shared_rht_fused_metal),
    "fast_shared.roofline": ("fast-shared", _collect_fast_shared_roofline),
    "fast_shared.rope_q064": ("fast-shared", _collect_fast_shared_rope_q064),
    "fast_shared.sparse_kv": ("fast-shared", _collect_fast_shared_sparse_kv),
    "fast_shared.split_trellis_metal": ("fast-shared", _collect_fast_shared_split_trellis_metal),
    "fast_shared.sub2_moe_metal": ("fast-shared", _collect_fast_shared_sub2_moe),
    "fast_shared.subspace_adapter": ("fast-shared", _collect_fast_shared_subspace_adapter),
    "fast_search.backends.metal_topk": ("fast-search", _collect_fast_search_metal_topk),
    "fast_search.vpack": ("fast-search", _collect_fast_search_vpack),
    "fast_shared.weighted_cvp": ("fast-shared", _collect_fast_shared_weighted_cvp),
    "fast_shared.xor_trellis_metal": ("fast-shared", _collect_fast_shared_xor_trellis_metal),
    "fast_shared.xort3_metal": ("fast-shared", _collect_fast_shared_xort3_metal),
}

REGISTERED_MODULES: frozenset[str] = frozenset(MODULE_COLLECTORS.keys())


def collect_repo_kernels(
    repo_root: Path,
    *,
    packages: Sequence[str] | None = None,
    modules: Sequence[str] | None = None,
) -> list[KernelAuditSpec]:
    """Collect ``KernelAuditSpec`` entries from registered repo modules (lazy MLX import)."""
    _ensure_repo_src_on_path(repo_root)
    pkg_filter = set(packages) if packages else None
    mod_filter = set(modules) if modules else None

    specs: list[KernelAuditSpec] = []
    seen_global: set[str] = set()
    try:
        for mod_name in sorted(MODULE_COLLECTORS.keys()):
            pkg_name, collector = MODULE_COLLECTORS[mod_name]
            if pkg_filter is not None and pkg_name not in pkg_filter:
                continue
            if mod_filter is not None and mod_name not in mod_filter:
                continue
            ctx = _CollectorCtx(repo_root, pkg_name, mod_name)
            try:
                collector(ctx)
            except Exception as exc:
                ctx.specs.append(
                    KernelAuditSpec(
                        key=f"{mod_name}::collector_error",
                        package=pkg_name,
                        module=mod_name,
                        label="collector_error",
                        capture_error=f"collector failed: {exc}",
                    )
                )
            for sp in ctx.specs:
                if sp.key in seen_global:
                    raise ValueError(f"Duplicate kernel audit key across repo collection: {sp.key}")
                seen_global.add(sp.key)
            specs.extend(ctx.specs)
    finally:
        _scrub_sys_modules_stubs()
    return specs


# ---------------------------------------------------------------------------
# Shrink-Only Baseline Ratchet & Reporting
# ---------------------------------------------------------------------------

def _parse_baseline_entry(raw: Any) -> tuple[int, bool]:
    """Return ``(max_spill_bytes, allow_const_device_violation)`` for a baseline entry."""
    if raw is None:
        return 0, False
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(raw), False
    if isinstance(raw, Mapping):
        return int(raw.get("spill_bytes", 0)), bool(raw.get("const_device_violation", False))
    raise ValueError(f"Unsupported baseline entry format: {raw!r}")


def _extract_arch_kernels(baseline: Mapping[str, Any] | None, gpu_generation: str) -> dict[str, Any] | None:
    if baseline is None or not isinstance(baseline, Mapping) or not baseline:
        return None
    if "architectures" in baseline:
        archs = baseline["architectures"]
        if not isinstance(archs, Mapping):
            return None
        arch_sec = archs.get(gpu_generation)
        if not isinstance(arch_sec, Mapping):
            return None
        kernels = arch_sec.get("kernels")
        if not isinstance(kernels, Mapping):
            return None
        return dict(kernels)
    if "schema_version" in baseline:
        return None
    # Support flat ``{"apple9": {...}}`` or direct ``{key: spill_bytes}`` in unit tests
    arch_keys = set(_GPU_GEN_ORDER.keys()) | {"unknown"}
    if any(k in arch_keys for k in baseline):
        if gpu_generation not in baseline:
            return None
        sub = baseline[gpu_generation]
        if not isinstance(sub, Mapping):
            return None
        if "kernels" in sub:
            return dict(sub["kernels"]) if isinstance(sub["kernels"], Mapping) else None
        return dict(sub)
    return dict(baseline)


def evaluate_ratchet(
    results: Sequence[KernelAuditResult],
    *,
    mode: Literal["strict", "baseline"] = "strict",
    baseline: Mapping[str, Any] | None = None,
    gpu_generation: str = "apple9",
    unregistered_modules: Sequence[str] = (),
    precision_contracts: Mapping[str, str | Sequence[str]] | None = None,
) -> RatchetVerdict:
    """Evaluate audit results under ``strict`` (0 B everywhere) or ``baseline`` (shrink-only ratchet), plus opt-in blocking ``precision_contract`` checks."""
    # Pre-validate external contract overrides (fail-closed even when `results` is empty)
    ext_contracts: dict[str, tuple[str, ...]] = {
        str(k): normalize_precision_contract(v) for k, v in (precision_contracts or {}).items()
    }

    failures: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    legacy_spills: list[dict[str, Any]] = []

    unreg = sorted(unregistered_modules)
    for mod in unreg:
        if ":" in mod:
            failures.append({
                "kind": "unregistered_builder",
                "module": mod.split(":", 1)[0],
                "builder": mod,
                "detail": "metal_kernel builder missing from spill_guard collector",
            })
        else:
            failures.append({"kind": "unregistered_module", "module": mod, "detail": "missing from spill_guard registry"})

    arch_baseline: dict[str, Any] | None = None
    if mode == "baseline":
        arch_baseline = _extract_arch_kernels(baseline, gpu_generation)
        if arch_baseline is None:
            failures.append({
                "kind": "missing_architecture_baseline",
                "gpu_generation": gpu_generation,
                "detail": f"No baseline entry found for architecture '{gpu_generation}'; run --update-baseline on this chip.",
            })
            arch_baseline = {}

    total_audited = 0
    zero_spill = 0
    spilling = 0
    skipped = 0
    compile_errors = 0
    const_violations = 0
    precision_violations = 0

    seen_result_keys: set[str] = set()
    for res in results:
        if res.key in seen_result_keys:
            failures.append({
                "kind": "duplicate_key",
                "key": res.key,
                "module": res.module,
                "detail": f"Duplicate audit result key detected: {res.key}",
            })
        seen_result_keys.add(res.key)
        if res.status == "skipped":
            skipped += 1
            continue
        total_audited += 1
        if not res.compile_ok or res.status != "ok" or res.spill_bytes is None:
            compile_errors += 1
            failures.append({
                "kind": res.status,
                "key": res.key,
                "module": res.module,
                "error": res.compile_error or "compilation or Mach-O parse failed",
            })
            continue

        sp = int(res.spill_bytes)
        if sp == 0:
            zero_spill += 1
        else:
            spilling += 1
        if res.const_device_violation:
            const_violations += 1

        if mode == "strict":
            if sp > 0:
                failures.append({
                    "kind": "spill",
                    "key": res.key,
                    "module": res.module,
                    "spill_bytes": sp,
                    "baseline_spill_bytes": 0,
                })
            if res.const_device_violation:
                failures.append({
                    "kind": "const_device_violation",
                    "key": res.key,
                    "module": res.module,
                    "error": res.const_device_error or "const device input address-space error",
                })
        else:
            assert arch_baseline is not None
            base_spill, base_const_ok = _parse_baseline_entry(arch_baseline.get(res.key))
            if sp > base_spill:
                failures.append({
                    "kind": "spill_regression",
                    "key": res.key,
                    "module": res.module,
                    "spill_bytes": sp,
                    "baseline_spill_bytes": base_spill,
                    "delta_bytes": sp - base_spill,
                })
            elif sp < base_spill:
                improvements.append({
                    "kind": "spill_improved",
                    "key": res.key,
                    "module": res.module,
                    "old_spill_bytes": base_spill,
                    "new_spill_bytes": sp,
                    "saved_bytes": base_spill - sp,
                })
            if res.const_device_violation and not base_const_ok:
                failures.append({
                    "kind": "const_device_violation",
                    "key": res.key,
                    "module": res.module,
                    "error": res.const_device_error or "const device input address-space error",
                })
            elif (not res.const_device_violation) and base_const_ok:
                improvements.append({
                    "kind": "const_device_fixed",
                    "key": res.key,
                    "module": res.module,
                })

            if 0 < sp <= base_spill:
                legacy_row: dict[str, Any] = {
                    "key": res.key,
                    "module": res.module,
                    "package": res.package,
                    "spill_bytes": sp,
                    "tg_sram_bytes": res.tg_sram_bytes,
                    "max_threads": res.max_threads,
                    "text_bytes": res.text_bytes,
                    "hot_path": res.hot_path,
                }
                if res.hw_advisories:
                    legacy_row["hw_advisories"] = list(res.hw_advisories)
                legacy_spills.append(legacy_row)

        # Opt-in blocking precision contract check (enforced in BOTH strict and baseline modes)
        merged_contracts = normalize_precision_contract(
            tuple(res.precision_contract) + ext_contracts.get(res.key, ())
        )
        if merged_contracts:
            violated, reasons = check_precision_contract(res.precision_audit, merged_contracts)
            if violated:
                precision_violations += 1
                failures.append({
                    "kind": "precision_contract_violation",
                    "key": res.key,
                    "module": res.module,
                    "contracts": list(merged_contracts),
                    "violated_contracts": violated,
                    "reasons": reasons,
                    "precision_flags": list(res.precision_flags),
                })

    legacy_spills.sort(key=lambda r: (-int(r["spill_bytes"]), r["key"]))
    return RatchetVerdict(
        passed=len(failures) == 0,
        mode=mode,
        gpu_generation=gpu_generation,
        total_audited=total_audited,
        zero_spill_count=zero_spill,
        spilling_count=spilling,
        skipped_count=skipped,
        compile_error_count=compile_errors,
        const_device_violation_count=const_violations,
        unregistered_modules=unreg,
        failures=failures,
        improvements=improvements,
        legacy_spills=legacy_spills,
        precision_contract_violation_count=precision_violations,
    )


def check_baseline_update_monotonicity(
    results: Sequence[KernelAuditResult],
    *,
    gpu_generation: str,
    existing_baseline: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return any violations that would loosen an existing architecture's baseline ratchet.

    When ``existing_baseline`` does not yet contain a section for ``gpu_generation`` (e.g.,
    creating a brand-new baseline file or recording a brand-new architecture such as
    ``apple10`` alongside ``apple9``), returns ``[]`` so first-time capture succeeds cleanly.
    When an architecture section already exists, ANY increase in ``spill_bytes`` (including a
    brand-new kernel with ``spill_bytes > 0``), ANY ``const_device_violation`` regression
    (``False -> True`` or brand-new kernel with ``const_device_violation=True``), or ANY
    compile/capture/parse error is reported as a violation.
    """
    violations: list[dict[str, Any]] = []
    if existing_baseline is None or not isinstance(existing_baseline, Mapping) or not existing_baseline:
        return violations

    existing_arch_kernels: dict[str, Any] | None = None
    if "architectures" in existing_baseline:
        archs = existing_baseline["architectures"]
        if not isinstance(archs, Mapping):
            raise ValueError("Existing baseline JSON has malformed non-mapping 'architectures' field.")
        if gpu_generation not in archs:
            return violations
        arch_sec = archs[gpu_generation]
        if not isinstance(arch_sec, Mapping) or not isinstance(arch_sec.get("kernels"), Mapping):
            raise ValueError(
                f"Existing baseline JSON has malformed '{gpu_generation}' architecture section."
            )
        existing_arch_kernels = dict(arch_sec["kernels"])
    else:
        existing_arch_kernels = _extract_arch_kernels(existing_baseline, gpu_generation)
        if existing_arch_kernels is None:
            return violations

    for res in results:
        if res.status == "skipped":
            continue
        if not res.compile_ok or res.status != "ok" or res.spill_bytes is None:
            violations.append({
                "kind": res.status,
                "key": res.key,
                "module": res.module,
                "error": res.compile_error or "compilation or Mach-O parse failed",
            })
            continue
        is_existing_entry = res.key in existing_arch_kernels
        old_spill, old_const = _parse_baseline_entry(existing_arch_kernels.get(res.key))
        new_spill = int(res.spill_bytes)
        if new_spill > old_spill:
            violations.append({
                "kind": "spill_loosen" if is_existing_entry else "new_spilling_kernel",
                "key": res.key,
                "module": res.module,
                "old_spill_bytes": old_spill,
                "new_spill_bytes": new_spill,
                "delta_bytes": new_spill - old_spill,
            })
        if res.const_device_violation and not old_const:
            violations.append({
                "kind": "const_device_loosen" if is_existing_entry else "new_const_device_violation",
                "key": res.key,
                "module": res.module,
                "old_const_device_violation": False,
                "new_const_device_violation": True,
                "error": res.const_device_error or "const device input address-space error",
            })
    return violations


def build_baseline_document(
    results: Sequence[KernelAuditResult],
    *,
    host_info: HostMetalInfo,
    existing_baseline: Mapping[str, Any] | None = None,
    allow_loosen: bool = False,
    loosen_reason: str | None = None,
) -> dict[str, Any]:
    """Construct a multi-architecture shrink-only baseline JSON document.

    Only non-zero spills and legacy ``const_device_violation`` entries are stored explicitly;
    omitted kernels implicitly carry a strict ``0 B`` / ``const_device_violation=false`` budget.
    Preserves other GPU generations already present in ``existing_baseline``.

    Enforces strict downward monotonicity whenever ``host_info.gpu_generation`` is already
    present in ``existing_baseline``: raises ``BaselineLoosenError`` unless ``allow_loosen=True``
    is passed with a non-empty ``loosen_reason``. Always fails closed on compile/parse errors
    or duplicate keys.
    """
    seen_keys: set[str] = set()
    for res in results:
        if res.key in seen_keys:
            raise ValueError(f"Duplicate kernel audit key in baseline results: {res.key}")
        seen_keys.add(res.key)
        if res.status not in ("ok", "skipped") or (res.status == "ok" and (not res.compile_ok or res.spill_bytes is None)):
            raise ValueError(
                f"Cannot build baseline with compile/capture/parse error in {res.key}: {res.compile_error or res.status}"
            )

    clean_reason = str(loosen_reason).strip() if loosen_reason is not None else ""
    if allow_loosen and not clean_reason:
        raise ValueError("allow_loosen=True requires a non-empty loosen_reason justification.")

    loosen_violations = check_baseline_update_monotonicity(
        results,
        gpu_generation=host_info.gpu_generation,
        existing_baseline=existing_baseline,
    )
    if loosen_violations and not allow_loosen:
        raise BaselineLoosenError(loosen_violations, gpu_generation=host_info.gpu_generation)

    architectures: dict[str, Any] = {}
    if isinstance(existing_baseline, Mapping) and isinstance(existing_baseline.get("architectures"), Mapping):
        for arch_k, arch_v in existing_baseline["architectures"].items():
            architectures[str(arch_k)] = copy.deepcopy(arch_v)

    ok_res = [r for r in results if r.status == "ok" and r.compile_ok and r.spill_bytes is not None]
    skipped = sum(1 for r in results if r.status == "skipped")
    zero_spill = sum(1 for r in ok_res if r.spill_bytes == 0)
    spilling = sum(1 for r in ok_res if (r.spill_bytes or 0) > 0)
    const_viols = sum(1 for r in ok_res if r.const_device_violation)

    kernels_map: dict[str, dict[str, Any]] = {}
    for res in sorted(ok_res, key=lambda r: (-(r.spill_bytes or 0), r.key)):
        sp = int(res.spill_bytes or 0)
        if sp > 0 or res.const_device_violation:
            entry: dict[str, Any] = {"spill_bytes": sp}
            if res.const_device_violation:
                entry["const_device_violation"] = True
            kernels_map[res.key] = entry

    arch_metadata: dict[str, Any] = {
        "device_name": host_info.device_name,
        "macos_version": host_info.macos_version,
        "supports_metal4": host_info.supports_metal4,
        "supports_apple10_nax": host_info.supports_apple10_nax,
        "total_audited": len(ok_res),
        "zero_spill_count": zero_spill,
        "spilling_count": spilling,
        "skipped_count": skipped,
        "const_device_violation_count": const_viols,
    }
    if loosen_violations and allow_loosen:
        arch_metadata["last_loosen_reason"] = clean_reason
        arch_metadata["last_loosened_kernels"] = sorted({str(v["key"]) for v in loosen_violations})

    architectures[host_info.gpu_generation] = {
        "metadata": arch_metadata,
        "kernels": kernels_map,
    }
    ordered_architectures = {
        k: architectures[k]
        for k in sorted(architectures.keys(), key=lambda ak: (_GPU_GEN_ORDER.get(ak, 999), ak))
    }

    return {
        "schema_version": 1,
        "description": (
            "Shrink-only Apple Silicon AGX Mach-O Field-14 stack-spill and const-device ratchet baseline. "
            "Kernels absent from `kernels` have an implicit 0 B / zero const-device budget."
        ),
        "architectures": ordered_architectures,
    }


def load_baseline(path: Path) -> dict[str, Any]:
    """Load a spill-guard baseline JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def format_audit_report(
    results: Sequence[KernelAuditResult],
    verdict: RatchetVerdict,
    *,
    host_info: HostMetalInfo,
    elapsed_sec: float | None = None,
    verbose: bool = False,
) -> str:
    """Format a crisp human-readable spill-guard summary, burn-down list, and failures."""
    lines: list[str] = []
    timing = f" in {elapsed_sec:.2f}s" if elapsed_sec is not None else ""
    status_tag = "PASS" if verdict.passed else "FAIL"
    lines.append(
        f"[fast-spill-guard] {status_tag} ({verdict.mode}, {host_info.device_name} / "
        f"{host_info.gpu_generation}, macOS {host_info.macos_version}){timing}"
    )
    prec_viol_part = (
        f" | precision_contract viol: {verdict.precision_contract_violation_count}"
        if verdict.precision_contract_violation_count
        else ""
    )
    lines.append(
        f"  Audited: {verdict.total_audited} | 0 B spill: {verdict.zero_spill_count} | "
        f">0 B spill: {verdict.spilling_count} | const_device viol: {verdict.const_device_violation_count}{prec_viol_part} | "
        f"compile/parse err: {verdict.compile_error_count} | skipped: {verdict.skipped_count}"
    )

    prec_ok = [
        r.precision_audit
        for r in results
        if r.status == "ok" and r.precision_audit is not None and r.precision_audit.available
    ]
    if prec_ok:
        mm_counts = {"fast": 0, "relaxed": 0, "safe": 0, "unknown": 0}
        contract_cnt = 0
        reassoc_cnt = 0
        unguarded_contract_cnt = 0
        fmuladd_cnt = 0
        user_binop_ineff_cnt = 0
        stdlib_call_fmf_cnt = 0
        safe_fmuladd_hint_cnt = 0
        for pa in prec_ok:
            mm_counts[pa.compiled_math_mode if pa.compiled_math_mode in mm_counts else "unknown"] += 1
            if pa.fp_contract_allowed:
                contract_cnt += 1
            if pa.fp_reassociate_allowed:
                reassoc_cnt += 1
            if "unguarded_contraction" in pa.flags:
                unguarded_contract_cnt += 1
            if pa.has_implicit_fmuladd:
                fmuladd_cnt += 1
            if "user_binop_pragma_ineffective" in pa.flags:
                user_binop_ineff_cnt += 1
            if "stdlib_call_fmf_retained" in pa.flags:
                stdlib_call_fmf_cnt += 1
            if "safe_mode_implicit_fmuladd" in pa.flags:
                safe_fmuladd_hint_cnt += 1
        mm_part = f"fast={mm_counts['fast']}, relaxed={mm_counts['relaxed']}, safe={mm_counts['safe']}"
        if mm_counts["unknown"]:
            mm_part += f", unknown={mm_counts['unknown']}"
        lines.append(
            f"  Precision (AIR): {len(prec_ok)}/{verdict.total_audited} parsed | "
            f"mathMode[{mm_part}] | "
            f"fp_contract={contract_cnt} (unguarded={unguarded_contract_cnt}, fmuladd={fmuladd_cnt}) | "
            f"fp_reassoc={reassoc_cnt}"
        )
        if user_binop_ineff_cnt or stdlib_call_fmf_cnt:
            lines.append(
                f"  Precision pragmas: user_binop_pragma_ineffective={user_binop_ineff_cnt} | "
                f"stdlib_call_fmf_retained={stdlib_call_fmf_cnt}"
            )
        if safe_fmuladd_hint_cnt:
            lines.append(
                f"  Precision hint: {safe_fmuladd_hint_cnt} MTLMathModeSafe kernel(s) emit implicit "
                "llvm.fmuladd without #pragma clang fp contract(off); add #pragma clang fp contract(off) "
                "for strict IEEE-754 non-contracted rounding."
            )

    if verdict.improvements:
        lines.append(f"\nCelebration! {len(verdict.improvements)} kernel(s) improved below baseline:")
        for imp in verdict.improvements:
            if imp["kind"] == "spill_improved":
                lines.append(
                    f"  IMPROVED: {imp['key']}: {imp['old_spill_bytes']} B -> {imp['new_spill_bytes']} B "
                    f"(-{imp['saved_bytes']} B)! Run --update-baseline to lock in the ratchet."
                )
            else:
                lines.append(
                    f"  FIXED:    {imp['key']}: const_device_violation resolved! Run --update-baseline to lock in."
                )

    if verdict.legacy_spills:
        lines.append(f"\nBurn-Down List (>0 B legacy spills within baseline: {len(verdict.legacy_spills)}):")
        lines.append(f"  {'Key':64s} | {'Spill(B)':>8s} | {'TG(B)':>7s} | {'Text(B)':>7s} | {'MaxT':>4s}")
        lines.append("  " + "-" * 102)
        for row in verdict.legacy_spills:
            tb_str = str(row.get("text_bytes")) if row.get("text_bytes") is not None else "-"
            lines.append(
                f"  {row['key']:64s} | {row['spill_bytes']:8d} | "
                f"{str(row['tg_sram_bytes']):>7s} | {tb_str:>7s} | {str(row['max_threads']):>4s}"
            )
            for adv in row.get("hw_advisories", ()):
                if adv.startswith("dual_cooperative_tensor_spill"):
                    lines.append(f"      hint: {adv}")

    adv_kernels = [r for r in results if r.status == "ok" and r.hw_advisories]
    if adv_kernels:
        n_coop = sum(1 for r in adv_kernels if any(a.startswith("dual_cooperative_tensor_spill") for a in r.hw_advisories))
        n_bloat = sum(1 for r in adv_kernels if any(a.startswith("tensor_handle_text_bloat") for a in r.hw_advisories))
        n_tg = sum(1 for r in adv_kernels if any(a.startswith("tg_sram_") for a in r.hw_advisories))
        lines.append(
            f"  HW Advisories (non-blocking): {len(adv_kernels)} kernel(s) | "
            f"dual_coop_spill={n_coop} | tensor_handle_bloat={n_bloat} | tg_sram_stride={n_tg}"
        )

    if verdict.failures:
        lines.append(f"\nFailures ({len(verdict.failures)}):")
        for fail in verdict.failures:
            kind = fail["kind"]
            if kind in ("spill", "spill_regression"):
                lines.append(
                    f"  FAIL [{kind}] {fail['key']}: {fail['spill_bytes']} B > baseline {fail['baseline_spill_bytes']} B"
                )
            elif kind == "const_device_violation":
                lines.append(f"  FAIL [const_device] {fail['key']}: {fail.get('error', '')}")
            elif kind == "precision_contract_violation":
                viol_str = ",".join(fail.get("violated_contracts", ()))
                reason_str = "; ".join(fail.get("reasons", ()))
                lines.append(f"  FAIL [precision_contract:{viol_str}] {fail['key']}: {reason_str}")
            elif kind == "unregistered_module":
                lines.append(f"  FAIL [unregistered_module] {fail['module']}: {fail.get('detail', '')}")
            elif kind == "unregistered_builder":
                lines.append(f"  FAIL [unregistered_builder] {fail.get('builder', fail.get('module', ''))}: {fail.get('detail', '')}")
            else:
                lines.append(f"  FAIL [{kind}] {fail.get('key', fail.get('gpu_generation', ''))}: {fail.get('error', fail.get('detail', ''))}")

    if verbose:
        ok_sorted = sorted(
            [r for r in results if r.status == "ok"],
            key=lambda r: (-(r.spill_bytes or 0), r.key),
        )
        lines.append(f"\nAll Audited Kernels ({len(ok_sorted)}):")
        lines.append(
            f"  {'Key':64s} | {'Spill(B)':>8s} | {'TG(B)':>7s} | {'MaxT':>4s} | {'ConstDev':>8s} | Precision"
        )
        lines.append("  " + "-" * 136)
        for r in ok_sorted:
            cd = "VIOL" if r.const_device_violation else "ok"
            if r.precision_audit is not None and r.precision_audit.available:
                pa = r.precision_audit
                tags: list[str] = []
                if pa.fp_contract_allowed:
                    tags.append("fmuladd" if pa.has_implicit_fmuladd and not (pa.fmf_mask & _LLVM_FMF_ALLOW_CONTRACT) else "contract")
                if pa.fp_reassociate_allowed:
                    tags.append("reassoc")
                if pa.has_fast_transcendental:
                    tags.append("fast_fn")
                if pa.has_fp16_transcendental:
                    tags.append("fp16_trans")
                if pa.has_fast_fmax:
                    tags.append("fast_fmax")
                if pa.has_fast_fmin:
                    tags.append("fast_fmin")
                if pa.has_fast_tanh:
                    tags.append("fast_tanh")
                if pa.has_fast_exp:
                    tags.append("fast_exp")
                if pa.has_fast_clamp:
                    tags.append("fast_clamp")
                if "user_binop_pragma_ineffective" in pa.flags:
                    tags.append("user_binop_pragma_ineffective")
                if "stdlib_call_fmf_retained" in pa.flags:
                    tags.append("stdlib_call_fmf")
                if "safe_mode_implicit_fmuladd" in pa.flags:
                    tags.append("safe_fmuladd_hint")
                if "strict_ieee" in pa.flags:
                    tags.append("strict")
                prec_str = f"{pa.compiled_math_mode}[{','.join(tags)}]" if tags else pa.compiled_math_mode
            else:
                prec_str = r.compiled_math_mode or r.math_mode
            lines.append(
                f"  {r.key:64s} | {str(r.spill_bytes):>8s} | {str(r.tg_sram_bytes):>7s} | "
                f"{str(r.max_threads):>4s} | {cd:>8s} | {prec_str}"
            )

    return "\n".join(lines)


__all__ = [
    "AgxBinaryMetadata",
    "AirPrecisionMetadata",
    "BaselineLoosenError",
    "DEFAULT_REPO_PRECISION_CONTRACTS",
    "HostMetalInfo",
    "KAHAN_LOG1P_MSL",
    "KernelAuditResult",
    "KernelAuditSpec",
    "MODULE_COLLECTORS",
    "REGISTERED_MODULES",
    "RatchetVerdict",
    "SYNTHETIC_SPILL_1K_MSL",
    "SYNTHETIC_ZERO_SPILL_MSL",
    "VALID_PRECISION_CONTRACTS",
    "analyze_kernel_hw_advisories",
    "analyze_tg_sram_stride_advisories",
    "audit_kernel_spec",
    "audit_kernel_specs",
    "build_baseline_document",
    "build_standalone_msl",
    "check_baseline_update_monotonicity",
    "check_precision_contract",
    "check_registry_coverage",
    "collect_repo_kernels",
    "compile_and_inspect_msl",
    "detect_host_metal_info",
    "discover_metal_kernel_builders",
    "discover_metal_kernel_modules",
    "evaluate_ratchet",
    "find_captured_stub_leaks",
    "format_audit_report",
    "is_metal_compiler_available",
    "load_baseline",
    "normalize_precision_contract",
    "parse_agx_binary_metadata",
    "parse_air_precision_metadata",
]
