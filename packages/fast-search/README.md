# Fast Search

Search document embeddings with NumPy. The library supports cosine similarity, multi-vector document ranking, BM25 lexical search, sparse vectors, hybrid ranking and optional reranking. BM25 uses native CPU acceleration when available.

## Install

```bash
# Cross-platform CPU-only (Linux x86_64/ARM64 or macOS — numpy only, zero MLX)
pip install -e packages/fast-search

# With optional Apple Silicon Metal GPU acceleration
pip install -e "packages/fast-search[metal]"
```

## Search existing vectors

Use a two-dimensional NumPy array of document embeddings and the matching query embedding space.

```sh
fast-search index vectors.npy documents
fast-search inspect documents
fast-search search documents queries.npy -k 5
```

## Add more documents

```python
import numpy as np
from fast_search import CompactRetrievalIndex

index = CompactRetrievalIndex(np.eye(2, dtype=np.float32))
index.append([[1, 1]])
index.save_mmap("example-index")
loaded = CompactRetrievalIndex.load_mmap("example-index")
try:
    print(loaded.search([0, 1], k=2))
finally:
    loaded.close()
```

Append changes an in-memory index. Save to a fresh directory to persist the result. The default stores normalized float32 vectors at four bytes per dimension. Budget for these arrays and any document sidecars before rebuilding. Rebuild incompatible index formats from source documents or ordinary embedding arrays.

Use the model-specific embedding commands for text input and query encoding. Their `index` and `search` commands share this format. Dense retrieval works without a text sidecar. Lexical, hybrid and reranking modes require corpus text.

## Compressed search

For an index that can stay compressed on disk and during the first pass, write a VPack file. Use the same embedding model for documents and queries. This example builds a four-bit scalar index with 128 dimensions and checks that searching with a stored vector returns it.

```python
import numpy as np
from fast_search import open_vpack_v3, write_vpack_v3

docs = np.random.default_rng(7).standard_normal((256, 128)).astype(np.float32)
write_vpack_v3("documents.vpack", docs, codec="osq_4b", include_rerank_fp16=False)
with open_vpack_v3("documents.vpack") as handle:
    ids, scores = handle.index.search_dense(docs[:1], k=5, use_metal=False)
    assert ids[0, 0] == 0
```

Use `fast-search profiles` to list presets and `fast-search inspect documents.vpack` to inspect a file. Check recall against the full-precision baseline on your own queries. A smaller payload can also need a codebook, vector scales, or a separate reranking file.

| Search format | Representation | When to try it |
|---|---|---|
| `gw1b_fwht` | One sign bit per rotated coordinate | Minimize scan size, then rerank |
| `osq_2b`, `osq_4b` | Two or four bits per coordinate | Start with the four-bit option for dense search |
| `pq4d_c16` | One of 16 centroids per four coordinates | Dense or multi-vector search with lookup tables |
| `e8_2b` | Bounded eight-dimensional lattice | Two-bit dense or multi-vector search |
| `e8q_c4` | One of 16 directions per eight coordinates | Compact dense-only indexes |

For PQ4D you can store FP16, Packed10 or Grouped9 values for a second pass over the best candidates. Packed10 uses a scale per row. Grouped9 uses one per 16 values. Adaptive rescoring is probabilistic. Use fixed-depth reranking for predictable candidate counts.

The NumPy directory and VPack are distinct formats. The `index` and `search` commands use NumPy directories. Use the Python API for compressed files. An unsupported codec requires rebuilding from the original embeddings. For an ordinary INT8 index, queries keep their full precision by default. Set `quantize_queries=True` to opt into quantized query scoring. Use `save_mmap(path, compact=True)` for an aligned binary shard. Save into a new directory.

## Native and browser clients

- The [Rust core](crates/vpack-core/README.md) reads VPack files and provides CPU and WebAssembly kernels.
- The optional [native Python wheel](crates/vpack-py/README.md) supports dense OSQ and PQ4D without compiling C++ on the client.
- The [browser example](examples/vpack-webgpu/README.md) uses WebGPU and WebAssembly. It includes offline search, range reads and worker recovery.

## Implementation references

The implementations use established techniques including [rotated scalar quantization](https://proceedings.mlr.press/v162/vargaftik22a.html), [RaBitQ](https://arxiv.org/abs/2405.12497), [product quantization with lookup tables](https://github.com/facebookresearch/faiss/wiki/Fast-accumulation-of-PQ-and-AQ-codes-%28FastScan%29), [E8 decoding](https://neilsloane.com/doc/Me83.pdf) and [E8Q](https://arxiv.org/abs/2612.06162).

Licensed under MIT.
