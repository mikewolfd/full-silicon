"""Measured vpack settings. Profile selection never probes hardware or changes a caller's filter."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Literal

from fast_search.codecs.common import VPackV3Codec

DEFAULT_VPACK_CODEC: VPackV3Codec = "pq4d_c16"
DEFAULT_DENSE_RERANK_TOP_R = 64
DEFAULT_MAXSIM_RERANK_TOP_R = 128


@dataclass(frozen=True, slots=True)
class VPackProfile:
    """Arguments for a matching index and search. Batch size is a throughput hint."""

    depth: int
    codec: VPackV3Codec | Literal["binary_i8", "ivf_pq4d", "osq_2b", "osq_4b", "metal_ivf_gw1b", "metal_ivf_pq4d", "sparse_fssp"] = DEFAULT_VPACK_CODEC
    precision: Literal["fp16", "int8", "packed10", "grouped9", "none"] = "fp16"
    batch: int = 1
    use_metal: bool | Literal["auto"] = False
    nprobe: int | None = None
    maxsim: bool = False
    hybrid: bool = False
    sparse: bool = False
    sparse_weight: float | None = None
    sparseup_profile: Literal["e8_3b", "e8_hetero", "e8_2b", "bf16", "fp32"] | None = None
    filtered: bool = False
    prefer_masked_scan: bool = False
    rescore_width_z: float | None = None
    rerank_on_cpu: bool | Literal["auto"] = "auto"
    answer: bool = False
    min_cosine: float | None = None
    min_lead: float | None = None
    pca_dim: int | None = None
    rot_mode: int | None = None
    quant_mode: int = 0

    def build(self, vectors, **options):
        """Build an in-memory index. IVF trains on the same prefix used by the profile sweep."""
        if self.codec == "sparse_fssp":
            from fast_search.sparse import SparseInvertedIndex

            options.setdefault("max_terms_per_doc", self.depth)
            return SparseInvertedIndex.build(vectors, **options)
        if self.codec in ("osq_2b", "osq_4b"):
            from fast_search.codecs.osq import OsqIndex

            options.setdefault("include_rerank_fp16", self.precision != "none")
            if self.pca_dim is not None:
                options.setdefault("pca_dim", self.pca_dim)
            if self.rot_mode is not None:
                options.setdefault("rot_mode", self.rot_mode)
            if self.quant_mode != 0:
                options.setdefault("quant_mode", self.quant_mode)
            return OsqIndex.build(vectors, codec=self.codec, **options)
        if self.codec in ("metal_ivf_gw1b", "metal_ivf_pq4d"):
            from fast_search.backends.ivf_metal import MetalIVFIndex

            m_codec = "gw1b_fwht" if self.codec == "metal_ivf_gw1b" else "pq4d_c16"
            options.setdefault("nlist", 128)
            options.setdefault("chunk_rows", 8192)
            options.setdefault("include_rerank_fp16", self.precision != "none")
            return MetalIVFIndex.build(vectors, codec=m_codec, **options)
        if self.codec == "ivf_pq4d":
            from fast_search.ivf import IVFPQ4DIndex

            doc_ids = options.pop("doc_ids", None)
            if doc_ids is not None and len(doc_ids) != len(vectors):
                raise ValueError("doc_ids must match the number of vectors")
            index = IVFPQ4DIndex.build(
                vectors[:100_000],
                nlist=128,
                doc_ids=None if doc_ids is None else doc_ids[:100_000],
                **options,
            )
            for start in range(100_000, len(vectors), 100_000):
                index.append(
                    vectors[start : start + 100_000],
                    doc_ids=None if doc_ids is None else doc_ids[start : start + 100_000],
                )
            return index
        if self.codec == "binary_i8":
            from fast_search.index import CompactRetrievalIndex

            return CompactRetrievalIndex(vectors, mode="binary_int8", **options)
        from fast_search.vpack import CompressedVPackIndex

        if (options.get("doc_offsets") is not None) != self.maxsim:
            raise ValueError("Only high_precision_maxsim requires and accepts doc_offsets")
        options.setdefault("use_metal", False)
        if self.rescore_width_z is not None:
            options.setdefault("include_sigma_u8", True)
        rr_prec = None if self.precision == "none" else self.precision
        index = CompressedVPackIndex.build(vectors, codec=self.codec, rerank_precision=rr_prec, **options)
        index._stored_depth = self.depth
        return index

    def search(self, index, queries, k: int = 10, **options):
        """Return IDs then scores. Supply filters explicitly, even with the filtered profile."""
        if self.filtered and options.get("allow_mask") is None and options.get("allow_ids") is None:
            raise ValueError("Filtered search requires allow_mask or allow_ids")
        if self.answer:
            lexical = options.pop("bm25_index", None)
            texts = options.pop("texts", None)
            if lexical is not None:
                if texts is None:
                    raise ValueError("Answer with BM25 requires query texts")
                import numpy as np

                # Keep the vector API's shape, even for a batch containing one request.
                texts = [texts] if isinstance(texts, str) else list(texts)
                shape = np.shape(queries)
                if len(shape) not in (1, 2) or len(texts) != (1 if len(shape) == 1 else shape[0]):
                    raise ValueError("Provide exactly one query text per vector")
                if len(shape) == 1:
                    texts = texts[0]
                pipe = self.pipeline(index, lexical, max_threads=options.pop("max_threads", 0))
                return pipe.search(texts, queries, k=k, **options)
        if self.hybrid:
            raise ValueError("Use profile.pipeline(index, bm25_index).search with text and vectors")
        if self.codec == "sparse_fssp":
            allow_ids = options.pop("allow_ids", None)
            if allow_ids is not None and "candidate_ids" not in options:
                options["candidate_ids"] = allow_ids
            if isinstance(queries, dict) or (
                isinstance(queries, (list, tuple)) and (len(queries) == 0 or isinstance(queries[0], tuple))
            ):
                return index.score(queries, top_k=k, **options)
            return index.score_batch(queries, top_k=k, **options)
        if self.codec in ("osq_2b", "osq_4b"):
            use_rr = self.precision != "none"
            kwargs = {
                "rerank_top_r": self.depth if use_rr else None,
                "use_rerank": use_rr,
                **options,
            }
            return index.search_dense(queries, k=k, **kwargs)
        if self.codec in ("metal_ivf_gw1b", "metal_ivf_pq4d"):
            kwargs = {
                "nprobe": self.nprobe,
                "rerank_k": self.depth,
                "rerank_on_cpu": self.rerank_on_cpu,
                **options,
            }
            scores, ids = index.search(queries, top_k=k, **kwargs)
            return ids, scores
        if self.codec == "ivf_pq4d":
            kwargs = {"nprobe": self.nprobe, "rerank_k": self.depth, **options}
            scores, ids = index.search(queries, top_k=k, **kwargs)
            return ids, scores
        kwargs = {"rerank_top_r": self.depth, **options}
        if self.codec == "binary_i8":
            return index.search(queries, k=k, **kwargs)
        kwargs.setdefault("use_metal", self.use_metal)
        if self.prefer_masked_scan:
            kwargs.setdefault("prefer_masked_scan", True)
        if self.rescore_width_z is not None:
            kwargs.setdefault("rescore_width_z", self.rescore_width_z)
        if self.use_metal is True and self.rerank_on_cpu != "auto":
            kwargs.setdefault("rerank_on_cpu", self.rerank_on_cpu)
        search = index.search_maxsim if self.maxsim else index.search_dense
        return search(queries, k=k, **kwargs)

    def match_batch(self, index, queries, *, allowed_rids=None, min_cosine=None, min_lead=None):
        """Return one (resource ID, raw cosine) per query, or None to defer.

        Use a CompactRetrievalSemanticIndex so aliases of the same resource
        never compete for the lead. Use search_rids_batch for raw alternatives.
        """
        if self.min_cosine is None or self.min_lead is None:
            raise ValueError("Use the match profile for confidence-based matching")
        floor = self.min_cosine if min_cosine is None else float(min_cosine)
        lead = self.min_lead if min_lead is None else float(min_lead)
        if not -1 <= floor <= 1 or not 0 <= lead <= 2:
            raise ValueError("min_cosine must be in [-1, 1] and min_lead in [0, 2]")
        # Include a runner-up just below the floor if it can still prevent acceptance.
        rows = index.search_rids_batch(
            queries,
            top_k=10,
            min_cosine=max(-1.0, floor - lead),
            allowed_rids=allowed_rids,
            rerank_top_r=self.depth,
        )
        return [
            row[0]
            if row
            and math.isfinite(row[0][1])
            and row[0][1] >= floor
            and (len(row) == 1 or row[0][1] - row[1][1] >= lead)
            else None
            for row in rows
        ]

    def pipeline(
        self,
        index,
        bm25_index=None,
        *,
        sparse_index=None,
        sparse_encoder=None,
        max_threads: int = 0,
    ):
        """Build once for repeated text + vector requests with identical row ordering."""
        if not (self.hybrid or self.answer):
            raise ValueError("Only the hybrid, hybrid_sparseup, and answer profiles support pipeline()")
        if sparse_index is not None:
            from fast_search.sparse import HybridSparsePipeline

            return HybridSparsePipeline(
                dense_index=index,
                sparse_index=sparse_index,
                bm25_index=bm25_index,
                sparse_encoder=sparse_encoder,
                fusion_mode="tmm_cc",
                dense_weight=1.0,
                bm25_weight=0.25 if bm25_index is not None else 0.0,
                sparse_weight=0.5 if self.sparse_weight is None else float(self.sparse_weight),
                dense_use_metal=None if self.use_metal == "auto" else self.use_metal,
                dense_metal_min_batch=8 if self.use_metal == "auto" else None,
                dense_rerank_top_r=self.depth,
                dense_max_threads=max_threads,
            )
        if self.sparse:
            raise ValueError(
                "hybrid_sparseup.pipeline() requires sparse_index (a SparseInvertedIndex .fssp); "
                "use vpack_profile('web_search') for BM25-only hybrid search"
            )
        if bm25_index is None:
            raise ValueError("pipeline() requires bm25_index (or sparse_index for hybrid_sparseup)")
        from fast_search.hybrid import HybridRetrievalPipeline

        return HybridRetrievalPipeline(
            dense_index=index,
            bm25_index=bm25_index,
            dense_use_metal=None if self.use_metal == "auto" else self.use_metal,
            # The 33-shard Packed10 run favored CPU at 1–2, varied at 4 and favored Metal at 8–16.
            dense_metal_min_batch=8 if self.use_metal == "auto" else None,
            dense_rerank_top_r=self.depth,
            fusion_mode="tmm_cc",
            dense_max_threads=max_threads,
            bm25_weight=1.0 if self.answer else 0.25,
            **({"dense_top_k": 50, "bm25_top_k": 50} if self.answer else {}),
        )

    @property
    def write_kwargs(self) -> dict[str, Any]:
        """Arguments to write_vpack. Only v3 stores a default depth."""
        if self.codec == "sparse_fssp":
            raise ValueError("Use SparseInvertedIndex.save(path) / open_sparse_index(path) for .fssp sparse indexes")
        if self.codec in ("osq_2b", "osq_4b"):
            kw: dict[str, Any] = {
                "mode": self.codec,
                "include_rerank_fp16": self.precision != "none",
                "default_rerank_top_r": self.depth,
                "use_metal": False,
            }
            if self.precision != "none":
                kw["rerank_precision"] = self.precision
            if self.pca_dim is not None:
                kw["pca_dim"] = self.pca_dim
            if self.rot_mode is not None:
                kw["rot_mode"] = self.rot_mode
            if self.quant_mode != 0:
                kw["quant_mode"] = self.quant_mode
            return kw
        if self.codec in ("metal_ivf_gw1b", "metal_ivf_pq4d"):
            raise ValueError("MetalIVFIndex is an in-memory GPU IVF index; use save_ivf_index for CPU IVF")
        if self.codec == "ivf_pq4d":
            raise ValueError("Use save_ivf_index for an IVF index")
        if self.codec == "binary_i8":
            return {"mode": self.codec}
        return {
            "mode": self.codec,
            "rerank_precision": None if self.precision == "none" else self.precision,
            "default_rerank_top_r": self.depth,
            "use_metal": False,
        }


_BASE = {
    "general": VPackProfile(DEFAULT_DENSE_RERANK_TOP_R),
    "interactive": VPackProfile(40),
    # The extra 46 microseconds on M4 Pro cut queries missing a neighbor from 82 to 8.
    "local_rag": VPackProfile(128),
    "answer": VPackProfile(128, answer=True),
    "match": VPackProfile(32, min_cosine=0.65, min_lead=0.005),
    "agent_memory": VPackProfile(64, precision="packed10"),
    "vocabulary": VPackProfile(32),
    "hybrid": VPackProfile(256, hybrid=True),
    # Learned-sparse SPARSEUP-v2 (E8-3b 62.3 MB + FSSP0001 mmap): 0.66 ms warm / 8.7 ms M5 GPU E2E / 0.4709 FiQA test nDCG.
    "sparse": VPackProfile(256, "sparse_fssp", "none", sparse=True, sparseup_profile="e8_3b"),
    # Official M5 FiQA winner: PQ4D+Packed10 R384 + BM25 (0.25) + SPARSEUP-v2 E8-3b (0.5) via tmm_cc (0.3868 dev / 0.5368 test nDCG, 1.29 ms warm).
    "hybrid_sparseup": VPackProfile(
        384,
        DEFAULT_VPACK_CODEC,
        "packed10",
        hybrid=True,
        sparse=True,
        sparse_weight=0.5,
        sparseup_profile="e8_3b",
        use_metal="auto",
    ),
    # Packed10 minimized Zstd transfer on the BGE Small record benchmark.
    "web_search": VPackProfile(384, precision="packed10", hybrid=True, use_metal="auto"),
    # Fused global PCA-192 + Paley H_12 + wire-aligned 2-nibble OSQ-4b (`fs-mkbo`): 4.3x smaller wire & 5.2x less RAM vs Packed10.
    "web_search_v2": VPackProfile(
        10,
        "osq_4b",
        "none",
        hybrid=True,
        pca_dim=192,
        rot_mode=4,
        quant_mode=0,
    ),
    "bulk": VPackProfile(48, batch=256),
    # Pure-CPU zero-rerank OSQ-4b cuts 100K offline footprint 2.26x (51.6 MB vs 116.6 MB binary_i8) at >=95.5% recall.
    "offline": VPackProfile(10, "osq_4b", "none"),
    "filtered": VPackProfile(64, filtered=True),
    "filtered_fast": VPackProfile(256, precision="grouped9", filtered=True, prefer_masked_scan=True, rescore_width_z=2.5),
    "high_precision": VPackProfile(384),
    # Adaptive z=2.5 cut M4 Pro LegalBench-RAG MaxSim p50 from 0.663 ms -> 0.517 ms (1.28x) at exact 100.00% recall.
    "high_precision_maxsim": VPackProfile(DEFAULT_MAXSIM_RERANK_TOP_R, maxsim=True, rescore_width_z=2.5),
    "large": VPackProfile(64, "ivf_pq4d", nprobe=28),
    "large_99": VPackProfile(128, "ivf_pq4d", nprobe=80),
    "large_low_memory": VPackProfile(128, precision="grouped9"),
}
_M5 = {
    "interactive": VPackProfile(256, "binary_i8", "int8"),
    "match": VPackProfile(32, precision="grouped9", min_cosine=0.65, min_lead=0.005),
    "bulk": VPackProfile(48, batch=64),
    "large": VPackProfile(128, "ivf_pq4d", nprobe=24),
}
VPACK_PROFILES = (*_BASE, "search", "batch")


def vpack_profile(
    name: str = "general",
    *,
    chip: str | None = None,
    metal: bool | None = None,
    eligible: int | None = None,
    documents: int | None = None,
    batch_size: int | None = None,
) -> VPackProfile:
    """Web search selects CPU or Metal by batch size. Other profiles require opt-in."""
    if batch_size is not None and (
        not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if name == "search":
        # Decide before building the index. Never reinterpret an open index.
        batched_m5 = chip in ("M5", "Apple M5") and (batch_size or 1) >= 4
        name = (
            "large_99" if documents is not None and documents >= 1_000_000 and not batched_m5 else "general"
        )
    elif name == "batch":
        # Omitting the size requests the full suggested batch.
        metal = bool(metal) and (batch_size is None or batch_size >= 256)
        name = "bulk"
    if name not in _BASE:
        raise ValueError(f"Unknown vpack profile {name!r}")
    is_m5 = chip in ("M5", "Apple M5")
    if name in ("web_search", "hybrid_sparseup") and metal is not None:
        return replace(_BASE[name], use_metal=metal)
    if metal:
        if name == "bulk":
            if is_m5:
                # M5 NAX MMA-escape hits 29,236 QPS @ 99.99% recall (B=256) and keeps 99.49% at B=1.
                return VPackProfile(64, DEFAULT_VPACK_CODEC, "fp16", batch=256, use_metal=True, rerank_on_cpu=False)
            return VPackProfile(192, "e8q_c4", batch=256, use_metal=True)
        if name == "large":
            return VPackProfile(64, "metal_ivf_gw1b", "fp16", batch=4, use_metal=True, nprobe=32, rerank_on_cpu=True)
        if name == "large_99":
            return VPackProfile(256, "metal_ivf_gw1b", "fp16", batch=1, use_metal=True, nprobe=64, rerank_on_cpu=False)
        raise ValueError("Metal search is available for bulk, web_search, large, and large_99")
    if name == "filtered" and documents == 100_000:
        if eligible == 128:
            return VPackProfile(128, filtered=True)
        if eligible == 10_000:
            # Measured on these chips with both masks and ID filters. The FP16
            # refinement uses more memory, so keep unknown chips on Grouped9.
            if is_m5 or chip in ("M4 Pro", "Apple M4 Pro"):
                return VPackProfile(64, "osq_4b", "fp16", filtered=True)
            return VPackProfile(10_000, precision="grouped9", filtered=True)
    if is_m5 and name in _M5:
        return _M5[name]
    return _BASE[name]
