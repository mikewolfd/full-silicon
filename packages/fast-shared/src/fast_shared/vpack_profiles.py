"""Measured vpack settings. Profile selection never probes hardware or changes a caller's filter."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from ._vpack_common import VPackV3Codec

DEFAULT_VPACK_CODEC: VPackV3Codec = "pq4d_c16"
DEFAULT_DENSE_RERANK_TOP_R = 64
DEFAULT_MAXSIM_RERANK_TOP_R = 128


@dataclass(frozen=True, slots=True)
class VPackProfile:
    """Arguments for a matching index and search. Batch size is a throughput hint."""

    depth: int
    codec: VPackV3Codec | Literal["binary_i8", "ivf_pq4d"] = DEFAULT_VPACK_CODEC
    precision: Literal["fp16", "int8", "packed10", "grouped9"] = "fp16"
    batch: int = 1
    use_metal: bool | Literal["auto"] = False
    nprobe: int | None = None
    maxsim: bool = False
    hybrid: bool = False
    filtered: bool = False
    prefer_masked_scan: bool = False

    def build(self, vectors, **options):
        """Build an in-memory index. IVF trains on the same prefix used by the profile sweep."""
        if self.codec == "ivf_pq4d":
            from .vpack_ivf import IVFPQ4DIndex

            doc_ids = options.pop("doc_ids", None)
            if doc_ids is not None and len(doc_ids) != len(vectors):
                raise ValueError("doc_ids must match the number of vectors")
            index = IVFPQ4DIndex.build(
                vectors[:100_000], nlist=128, doc_ids=None if doc_ids is None else doc_ids[:100_000], **options
            )
            for start in range(100_000, len(vectors), 100_000):
                index.append(
                    vectors[start : start + 100_000],
                    doc_ids=None if doc_ids is None else doc_ids[start : start + 100_000],
                )
            return index
        if self.codec == "binary_i8":
            from .retrieval_index import CompactRetrievalIndex

            return CompactRetrievalIndex(vectors, mode="binary_int8", **options)
        from .vpack_compressed import CompressedVPackIndex

        if (options.get("doc_offsets") is not None) != self.maxsim:
            raise ValueError("Only high_precision_maxsim requires and accepts doc_offsets")
        options.setdefault("use_metal", False)
        index = CompressedVPackIndex.build(vectors, codec=self.codec, rerank_precision=self.precision, **options)
        index._stored_depth = self.depth
        return index

    def search(self, index, queries, k: int = 10, **options):
        """Return IDs then scores. Supply filters explicitly, even with the filtered profile."""
        if self.filtered and options.get("allow_mask") is None and options.get("allow_ids") is None:
            raise ValueError("Filtered search requires allow_mask or allow_ids")
        if self.hybrid:
            raise ValueError("Use profile.pipeline(index, bm25_index).search with text and vectors")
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
        search = index.search_maxsim if self.maxsim else index.search_dense
        return search(queries, k=k, **kwargs)

    def pipeline(self, index, bm25_index):
        """Combine vector and BM25 results from indexes with identical row order."""
        if not self.hybrid:
            raise ValueError("Only the hybrid profile supports pipeline()")
        from .hybrid_retrieval import HybridRetrievalPipeline

        return HybridRetrievalPipeline(
            dense_index=index,
            bm25_index=bm25_index,
            dense_use_metal=None if self.use_metal == "auto" else self.use_metal,
            # The 33-shard Packed10 run favored CPU at 1–2, varied at 4 and favored Metal at 8–16.
            dense_metal_min_batch=8 if self.use_metal == "auto" else None,
            dense_rerank_top_r=self.depth,
            fusion_mode="tmm_cc",
            bm25_weight=0.25,
        )

    @property
    def write_kwargs(self) -> dict[str, Any]:
        """Arguments to write_vpack. Only v3 stores a default depth."""
        if self.codec == "ivf_pq4d":
            raise ValueError("Use save_ivf_index for an IVF index")
        if self.codec == "binary_i8":
            return {"mode": self.codec}
        return {
            "mode": self.codec,
            "rerank_precision": self.precision,
            "default_rerank_top_r": self.depth,
            "use_metal": False,
        }


_BASE = {
    "general": VPackProfile(DEFAULT_DENSE_RERANK_TOP_R),
    "interactive": VPackProfile(40),
    # The extra 46 microseconds on M4 Pro cut queries missing a neighbor from 82 to 8.
    "local_rag": VPackProfile(128),
    "agent_memory": VPackProfile(64, precision="packed10"),
    "vocabulary": VPackProfile(32),
    "hybrid": VPackProfile(256, hybrid=True),
    # Packed10 minimized Zstd transfer on the BGE Small record benchmark.
    "web_search": VPackProfile(384, precision="packed10", hybrid=True, use_metal="auto"),
    "bulk": VPackProfile(48, batch=256),
    "offline": VPackProfile(192, "binary_i8", "int8"),
    "filtered": VPackProfile(64, filtered=True),
    "filtered_fast": VPackProfile(256, precision="grouped9", filtered=True, prefer_masked_scan=True),
    "high_precision": VPackProfile(384),
    "high_precision_maxsim": VPackProfile(DEFAULT_MAXSIM_RERANK_TOP_R, maxsim=True),
    "large": VPackProfile(64, "ivf_pq4d", nprobe=28),
    "large_99": VPackProfile(128, "ivf_pq4d", nprobe=80),
    "large_low_memory": VPackProfile(128, precision="grouped9"),
}
_M5 = {
    "interactive": VPackProfile(256, "binary_i8", "int8"),
    "bulk": VPackProfile(48, batch=64),
    "offline": VPackProfile(128, "binary_i8", "int8"),
    "large": VPackProfile(128, "ivf_pq4d", nprobe=24),
}
VPACK_PROFILES = tuple(_BASE)


def vpack_profile(
    name: str = "general",
    *,
    chip: str | None = None,
    metal: bool | None = None,
    eligible: int | None = None,
    documents: int | None = None,
) -> VPackProfile:
    """Web search selects CPU or Metal by batch size. Other profiles require opt-in."""
    if name not in _BASE:
        raise ValueError(f"Unknown vpack profile {name!r}")
    if name == "web_search" and metal is not None:
        return replace(_BASE[name], use_metal=metal)
    if metal:
        if name != "bulk":
            raise ValueError("Metal search is available for bulk and web_search")
        return VPackProfile(192, "e8q_c4", batch=256, use_metal=True)
    if name == "filtered" and documents == 100_000:
        if eligible == 128:
            return VPackProfile(128, filtered=True)
        if eligible == 10_000:
            return VPackProfile(10_000, precision="grouped9", filtered=True)
    if chip in ("M5", "Apple M5") and name in _M5:
        return _M5[name]
    return _BASE[name]
