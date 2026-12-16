"""CPU C++17 SIMD (`isa`, `cpu`, `bm25_cpp`, `ivf_native`) and optional Apple Silicon Metal (`ivf_metal`, `metal_topk`, `metal_d8`) backends."""

from __future__ import annotations

from .isa import (
    CpuBackendMode,
    VALID_CPU_BACKEND_MODES,
    X86_MULTI_ISA_TIERS,
    cpu_compile_flags,
    detect_cpu_isa,
    resolve_cpu_backend,
)

__all__ = [
    "CpuBackendMode",
    "VALID_CPU_BACKEND_MODES",
    "X86_MULTI_ISA_TIERS",
    "cpu_compile_flags",
    "detect_cpu_isa",
    "resolve_cpu_backend",
]
