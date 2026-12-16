"""CPU feature detection and optional Metal acceleration."""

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
