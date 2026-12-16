# Fast Search

Search document embeddings with NumPy. The library supports cosine similarity, multi-vector document ranking, BM25 lexical search, sparse vectors, hybrid ranking and optional reranking. BM25 uses native CPU acceleration when available.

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

Licensed under MIT.
