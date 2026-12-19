"""`fast-search`: Cross-platform compressed vector, IVF, MaxSim, BM25, PoTAS, and hybrid search.

Imports lazily so bare ``import fast_search`` completes in < 30 ms without loading MLX or compiling C++ kernels.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Math & ISA
    "truncate_and_normalize": ("fast_search._math", "truncate_and_normalize"),
    "CpuBackendMode": ("fast_search.backends.isa", "CpuBackendMode"),
    "VALID_CPU_BACKEND_MODES": ("fast_search.backends.isa", "VALID_CPU_BACKEND_MODES"),
    "detect_cpu_isa": ("fast_search.backends.isa", "detect_cpu_isa"),
    "resolve_cpu_backend": ("fast_search.backends.isa", "resolve_cpu_backend"),
    # Profiles
    "DEFAULT_VPACK_CODEC": ("fast_search.profiles", "DEFAULT_VPACK_CODEC"),
    "VPACK_PROFILES": ("fast_search.profiles", "VPACK_PROFILES"),
    "VPackProfile": ("fast_search.profiles", "VPackProfile"),
    "vpack_profile": ("fast_search.profiles", "vpack_profile"),
    # Codecs & .vpack v3
    "OsqIndex": ("fast_search.codecs.osq", "OsqIndex"),
    "OsqCodec": ("fast_search.codecs.osq", "OsqCodec"),
    "VALID_OSQ_CODECS": ("fast_search.codecs.osq", "VALID_OSQ_CODECS"),
    "VPackV3MmapHandle": ("fast_search.vpack", "VPackV3MmapHandle"),
    "open_vpack_v3": ("fast_search.vpack", "open_vpack_v3"),
    "write_vpack_v3": ("fast_search.vpack", "write_vpack_v3"),
    "make_fwht_signs": ("fast_search.codecs.common", "make_fwht_signs"),
    "fwht128x2": ("fast_search.codecs.common", "fwht128x2"),
    "rotate_factorized_q3": ("fast_search.codecs.common", "rotate_factorized_q3"),
    "rotate_paley_h12": ("fast_search.codecs.common", "rotate_paley_h12"),
    # Retrieval Index & IVF
    "CompactRetrievalIndex": ("fast_search.index", "CompactRetrievalIndex"),
    "CompressedCodec": ("fast_search.index", "CompressedCodec"),
    "IndexMode": ("fast_search.index", "IndexMode"),
    "L5EncoderMode": ("fast_search.index", "L5EncoderMode"),
    "WindowAgg": ("fast_search.index", "WindowAgg"),
    "VALID_COMPRESSED_CODECS": ("fast_search.index", "VALID_COMPRESSED_CODECS"),
    "VALID_INDEX_MODES": ("fast_search.index", "VALID_INDEX_MODES"),
    "build_compressed_index": ("fast_search.index", "build_compressed_index"),
    "open_compressed_index": ("fast_search.index", "open_compressed_index"),
    "save_compressed_index": ("fast_search.index", "save_compressed_index"),
    "build_ivf_index": ("fast_search.index", "build_ivf_index"),
    "open_ivf_index": ("fast_search.index", "open_ivf_index"),
    "save_ivf_index": ("fast_search.index", "save_ivf_index"),
    "IVFPQ4DIndex": ("fast_search.ivf", "IVFPQ4DIndex"),
    "IVFMaxSimIndex": ("fast_search.ivf", "IVFMaxSimIndex"),
    "MetalIVFIndex": ("fast_search.backends.ivf_metal", "MetalIVFIndex"),
    "RangeBundleBuildStats": ("fast_search.range_bundle", "RangeBundleBuildStats"),
    "RangeBundleReader": ("fast_search.range_bundle", "RangeBundleReader"),
    "RangeQueryResult": ("fast_search.range_bundle", "RangeQueryResult"),
    "RangeQueryTelemetry": ("fast_search.range_bundle", "RangeQueryTelemetry"),
    "coalesce_byte_ranges": ("fast_search.range_bundle", "coalesce_byte_ranges"),
    "fuse_tmm_cc": ("fast_search.range_bundle", "fuse_tmm_cc"),
    "pack_ivf_rslm_shards": ("fast_search.range_bundle", "pack_ivf_rslm_shards"),
    "pack_range_bundle": ("fast_search.range_bundle", "pack_range_bundle"),
    # Lexical, Sparse, Hybrid & PoTAS
    "BM25Index": ("fast_search.hybrid", "BM25Index"),
    "HybridSparsePipeline": ("fast_search.sparse", "HybridSparsePipeline"),
    "SparseInvertedIndex": ("fast_search.sparse", "SparseInvertedIndex"),
    "SparseRerankFusion": ("fast_search.sparse", "SparseRerankFusion"),
    "build_sparse_index": ("fast_search.sparse", "build_sparse_index"),
    "open_sparse_index": ("fast_search.sparse", "open_sparse_index"),
    "FSBM2Index": ("fast_search.bm25_wire", "FSBM2Index"),
    "SparseIndexV2": ("fast_search.sparse_v2", "SparseIndexV2"),
    "ImplicitMergeBPE": ("fast_search.sparse_v2", "ImplicitMergeBPE"),
    "SparseUpDocEncoder": ("fast_search.sparse_v2", "SparseUpDocEncoder"),
    "StaticLutExpander": ("fast_search.sparse_v2", "StaticLutExpander"),
    "SeekableTextStore": ("fast_search.seekable_text", "SeekableTextStore"),
    "MmapTextStore": ("fast_search.hybrid", "MmapTextStore"),
    "HybridRetrievalPipeline": ("fast_search.hybrid", "HybridRetrievalPipeline"),
    "GenRMRerankFusion": ("fast_search.hybrid", "GenRMRerankFusion"),
    "LayaRerankFusion": ("fast_search.rerank", "LayaRerankFusion"),
    "build_contextual_subchunk_index": ("fast_search.hybrid", "build_contextual_subchunk_index"),
    "encode_contextual_subchunks": ("fast_search.hybrid", "encode_contextual_subchunks"),
    "PoTASCalibrator": ("fast_search.potas", "PoTASCalibrator"),
    "PoTASConfig": ("fast_search.potas", "PoTASConfig"),
    "fit_potas_tail_calibration": ("fast_search.potas", "fit_potas_tail_calibration"),
    "potas_align_and_merge": ("fast_search.potas", "potas_align_and_merge"),
    "potas_align_and_merge_multi": ("fast_search.potas", "potas_align_and_merge_multi"),
    # Exact SHA-256 verbatim span store & deterministic FSTX0001 scans (fs-3n29 / fs-b2ob)
    "BookmarkBudgetError": ("fast_search.verbatim_store", "BookmarkBudgetError"),
    "BookmarkIntegrityError": ("fast_search.verbatim_store", "BookmarkIntegrityError"),
    "BookmarkSpanError": ("fast_search.verbatim_store", "BookmarkSpanError"),
    "ChunkSpanRecord": ("fast_search.verbatim_store", "ChunkSpanRecord"),
    "ContextBookmarkError": ("fast_search.verbatim_store", "ContextBookmarkError"),
    "ContextBookmarkIndex": ("fast_search.verbatim_store", "ContextBookmarkIndex"),
    "FullDocScanResult": ("fast_search.verbatim_store", "FullDocScanResult"),
    "ManifestSizeComparison": ("fast_search.verbatim_store", "ManifestSizeComparison"),
    "ScanMatch": ("fast_search.verbatim_store", "ScanMatch"),
    "SectionScanEntry": ("fast_search.verbatim_store", "SectionScanEntry"),
    "SectionScanResult": ("fast_search.verbatim_store", "SectionScanResult"),
    "SourceSpanBookmark": ("fast_search.verbatim_store", "SourceSpanBookmark"),
    "StructuralToc": ("fast_search.verbatim_store", "StructuralToc"),
    "StructuralTocEntry": ("fast_search.verbatim_store", "StructuralTocEntry"),
    "VerifiedSpan": ("fast_search.verbatim_store", "VerifiedSpan"),
    "build_structural_toc": ("fast_search.verbatim_store", "build_structural_toc"),
    "chunk_document_exact": ("fast_search.verbatim_store", "chunk_document_exact"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "backends",
        "bm25_wire",
        "cli",
        "codecs",
        "hybrid",
        "index",
        "ivf",
        "potas",
        "profiles",
        "range_bundle",
        "rerank",
        "seekable_text",
        "sparse",
        "sparse_v2",
        "verbatim_store",
        "vpack",
    }
)

__all__ = ["__version__", *sorted(_LAZY_EXPORTS.keys())]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"fast_search.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module 'fast_search' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__) | set(_LAZY_SUBMODULES))
