"""Compatibility imports for CPU query and embedding operations."""

from fast_search.backends.cpu import *  # noqa: F403
from fast_search.backends.isa import (
    _compiler_fingerprint as _compiler_fingerprint,
    _default_cache_dir as _default_cache_dir,
    _find_cxx_compiler as _find_cxx_compiler,
    detect_cpu_isa as detect_cpu_isa,
)
from ._llm_cpu_kernels import (
    get_cpu_ple_fast_lib as get_cpu_ple_fast_lib,
    ple_cache_insert_cpu as ple_cache_insert_cpu,
    ple_cache_probe_cpu as ple_cache_probe_cpu,
    ple_q4_g32_to_bf16_cpu as ple_q4_g32_to_bf16_cpu,
)
