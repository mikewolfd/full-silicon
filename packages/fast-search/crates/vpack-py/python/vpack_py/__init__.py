"""Standalone CPU search for dense v3 archives. No compiler or fast-search required."""

import numpy as np

from . import _native


class DenseIndex:
    """Own a copy of an archive and an optional external refinement payload."""

    def __init__(
        self,
        archive: bytes,
        *,
        sidecar: bytes | None = None,
        backend: str = "auto",
        max_threads: int = 4,
    ):
        self._index = _native.Index(archive, sidecar, backend, max_threads)
        self.max_threads = self._index.max_threads
        self.backend = self._index.backend
        self.dim = self._index.dim
        self.size = self._index.size

    def search_dense(
        self,
        queries,
        k=10,
        *,
        rerank_top_r=0,
        allow_bitset=None,
        return_active=False,
        query_vector_space=None,
    ):
        """Return read-only int32 vector IDs and float32 scores. Zero depth skips refinement."""
        q = np.asarray(queries, dtype=np.float32)
        if q.ndim not in (1, 2) or q.shape[-1] != self.dim:
            raise ValueError(f"expected [{self.dim}] or [B, {self.dim}]")
        words = None
        if allow_bitset is not None:
            mask = np.asarray(allow_bitset)
            if mask.dtype != np.uint64 or mask.shape != ((self.size + 63) // 64,):
                raise ValueError(
                    "allow_bitset must be a uint64 vector covering exactly N items"
                )
            words = mask.tobytes()
        ids, scores, peak = self._index.search(
            q.tobytes(), k, rerank_top_r, words, query_vector_space
        )
        shape = (*q.shape[:-1], k)
        result = (
            np.frombuffer(ids, np.int32).reshape(shape),
            np.frombuffer(scores, np.float32).reshape(shape),
        )
        return (*result, peak) if return_active else result
