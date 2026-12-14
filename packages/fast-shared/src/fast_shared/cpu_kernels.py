"""Backward-compatible facade unifying ``fast_search.backends.cpu`` and ``fast_shared._llm_cpu_kernels``."""

from __future__ import annotations

from fast_search.backends import cpu as _search_cpu
from fast_search.backends import isa as _search_isa
from fast_search.backends.cpu import *  # noqa: F401,F403
from fast_search.backends.cpu import (
    _BM25_CPP_BODY,
    _BM25_CPP_HEAD,
    _BM25_CPP_SOURCE,
    _MULTI_ISA_TIER_ISA_CAPS,
    _NF4_LUT_I8_NP,
    _RETRIEVAL_CPP_BODY,
    _RETRIEVAL_CPP_HEAD,
    _RETRIEVAL_CPP_SOURCE,
    _X86_MULTI_ISA_DISPATCH_BODY,
    _X86_MULTI_ISA_DISPATCH_CPP,
    _X86_MULTI_ISA_DISPATCH_HEAD,
    _as_gw1b_4bq_planes_u8,
    _as_gw1b_bits_u8,
    _as_pq4d_codes_u8,
    _bind_bm25_argtypes,
    _bind_retrieval_argtypes,
    _fwht_blocks_np,
    _make_rht_signs_np,
    _numpy_exact_topk_from_scores,
    _prepare_allow_bitset,
    _prepare_subset_ids,
    _unpack_allow_bitset_mask,
    _unpack_nf4_to_i8_numpy,
    _unpack_pq4d_fastscan_to_codes_u8_np,
)
from fast_search.backends.isa import (
    _COMMON_RUNTIME_CPP,
    _CXX_FINGERPRINT_CACHE,
    _CXX_FINGERPRINT_LOCK,
    _FsX86ProbeResult,
    _ISA_CACHE,
    _ISA_LOCK,
    _LIB_CACHE,
    _LIB_LOCK,
    _X86_CPUID_PROBE_CPP,
    _compile_shared_kernel,
    _compiler_fingerprint,
    _compute_x86_avx512_downclock_risk,
    _default_cache_dir,
    _find_cxx_compiler,
    _parse_cgroup_v1_quota_text,
    _parse_cgroup_v2_cpu_max_text,
    _parse_proc_cpuinfo_first_scalar,
    _parse_proc_cpuinfo_tokens,
    _probe_x86_cpuid_xcr0,
    _recommend_x86_backend,
    _sysctl_int,
    _sysctl_str,
)
from ._llm_cpu_kernels import *  # noqa: F401,F403
from ._llm_cpu_kernels import (
    _LOOMKV_CPP_BODY,
    _LOOMKV_CPP_HEAD,
    _LOOMKV_CPP_SOURCE,
    _PLE_FAST_CPP_SOURCE,
    _bind_loomkv_argtypes,
    _bind_ple_fast_argtypes,
)

__all__ = list(dict.fromkeys([*_search_cpu.__all__, *(
    "LOOMKV_DEFAULT_CHUNK_ELEMS",
    "LOOMKV_DEFAULT_HIST_STRIDE",
    "LOOMKV_MODE_EXP8",
    "LOOMKV_MODE_HIBYTE",
    "get_cpu_loomkv_lib",
    "get_cpu_ple_fast_lib",
    "loomkv_available",
    "loomkv_bf16_decode_u16",
    "loomkv_bf16_encode_u16",
    "ple_cache_insert_cpu",
    "ple_cache_probe_cpu",
    "ple_q4_g32_to_bf16_cpu",
)]))
