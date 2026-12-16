"""Compile selected public Metal kernels and report spill bytes without running inference."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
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
_AIR_FAST_TRANSCENDENTAL_RE = re.compile(
    rb"air\.fast_(?:exp|log|sin|cos|tan|asin|acos|atan|sinh|cosh|tanh|pow|rsqrt|sqrt|erf)"
)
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
        if self.precision_audit is not None:
            out["precision_audit"] = self.precision_audit.to_dict()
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


def _scan_air_bitcode(bc: bytes) -> dict[str, Any]:
    """Decode AIR compile metadata, function FP attributes, FastMathFlags, and intrinsics from LLVM bitcode."""
    if len(bc) < 8 or bc[:4] != b"BC\xc0\xde":
        raise ValueError("Invalid LLVM bitcode magic")

    reader = _LlvmBitReader(bc[4:])
    global_abbrevs: dict[int, list[list[tuple[str | int, int | None]]]] = {}
    air_compile_flags: set[str] = set()
    fn_fp_attrs: dict[str, str] = {}
    strtab_chunks: list[bytes] = []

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
        if bid == 15:  # METADATA_BLOCK_ID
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
        "has_implicit_fmuladd": b"llvm.fmuladd" in strtab,
        "has_explicit_fma": (
            (b"air.fma" in strtab)
            or (b"air.fast_fma" in strtab)
            or (b"llvm.fma" in strtab)
        ),
        "has_fast_transcendental": bool(_AIR_FAST_TRANSCENDENTAL_RE.search(strtab)),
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

    if (
        compiled_math_mode == "safe"
        and not fp_contract_allowed
        and not fp_reassociate_allowed
        and not has_fast_transcendental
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

    base_t = default_t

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
        hdr += "\ninline float log1p(float x) { return metal::log(1.0f + x); }\n"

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
) -> KernelAuditResult:
    """Compile raw standalone MSL, parse Mach-O Field-14 spill & AIR precision flags, and optionally check constant-buffer binding."""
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
        )

    const_violation = False
    const_err: str | None = None
    if const_msl_source is not None:
        c_ok, c_raw_err = bridge.check_frontend(
            const_msl_source, math_mode=math_mode, language_version=lang_ver
        )
        # Because `msl_source` already compiled cleanly with `device` inputs, ANY failure

        if not c_ok:
            const_violation = True
            const_err = _extract_concise_error(c_raw_err, max_lines=2, max_chars=240) or "const constant compile failure"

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
    )


def audit_kernel_spec(
    spec: KernelAuditSpec,
    *,
    host_info: HostMetalInfo | None = None,
) -> KernelAuditResult:
    """Compile and dual-check a single ``KernelAuditSpec`` on CPU."""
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
    )


def audit_kernel_specs(
    specs: Sequence[KernelAuditSpec],
    *,
    max_workers: int = 8,
    host_info: HostMetalInfo | None = None,
) -> list[KernelAuditResult]:
    """Audit a batch of ``KernelAuditSpec``s in parallel on CPU threads."""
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
        return [audit_kernel_spec(s, host_info=info) for s in specs]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda s: audit_kernel_spec(s, host_info=info), specs))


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
    ) -> None:
        hp_str, hp_flag = self._normalize_hot_path(hot_path, is_hot_path)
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
    ) -> None:
        hp_str, hp_flag = self._normalize_hot_path(hot_path, is_hot_path)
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
                )
            )
        finally:
            _restore_and_scrub_module(mod, saved)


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
            hot_path="2-stage Split-V argmax + confidence stats S1",
            t_metal=mtype,
            template_defs={"T": mtype, "V": "248077"},
            buf_overrides={
                "x": f"const device {mtype}*",
                "part_idx": "device int*",
                "part_stats": "device float*",
            },
        )
        ctx.capture_one(
            f"argmax_nan_splitv_s1_{tag}",
            am,
            lambda: am._get_argmax_nan_splitv_s1_kernel(),
            hot_path="2-stage Split-V NaN-safe argmax S1",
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
        hot_path="2-stage Split-V argmax + confidence stats S2",
        t_metal="float",
        buf_overrides={
            "part_idx": "const device int*",
            "part_stats": "const device float*",
            "out_idx": "device int*",
            "stats": "device float*",
        },
    )
    ctx.capture_one(
        "argmax_nan_splitv_s2",
        am,
        lambda: am._get_argmax_nan_splitv_s2_kernel(),
        hot_path="2-stage Split-V NaN-safe argmax S2",
        t_metal="float",
        buf_overrides={
            "part_idx": "const device int*",
            "part_val": "const device float*",
            "out_idx": "device int*",
        },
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


ModuleCollector = Callable[[_CollectorCtx], None]

MODULE_COLLECTORS: dict[str, tuple[str, ModuleCollector]] = {
    "fast_shared.sparse_kv": ("fast-shared", _collect_fast_shared_sparse_kv),
    "fast_shared.moe_router_metal": ("fast-shared", _collect_fast_shared_moe_router_metal),
    "fast_shared.exact_linear_kernels": ("fast-shared", _collect_fast_shared_exact_linear_kernels),
    "fast_shared.argmax": ("fast-shared", _collect_fast_shared_argmax),
}
REGISTERED_MODULES: frozenset[str] = frozenset(MODULE_COLLECTORS.keys())


def collect_repo_kernels(
    repo_root: Path,
    *,
    packages: Sequence[str] | None = None,
    modules: Sequence[str] | None = None,
) -> list[KernelAuditSpec]:
    """Collect ``KernelAuditSpec`` entries from registered repo modules (lazy MLX import)."""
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


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="Parallel compilation threads")
    parser.add_argument("--module", choices=sorted(REGISTERED_MODULES), action="append",
                        help="Limit the audit to a registered kernel module. May be repeated.")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    specs = collect_repo_kernels(Path.cwd(), modules=args.module)
    if not specs:
        parser.error("No Metal kernels found")
    results = audit_kernel_specs(specs, max_workers=args.workers)
    for result in results:
        print(json.dumps(result.to_dict(), sort_keys=True))
    return int(
        len(results) != len(specs)
        or any(
            not r.compile_ok or r.status != "ok" or r.spill_bytes != 0 or r.const_device_violation
            for r in results
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
