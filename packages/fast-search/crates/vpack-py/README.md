# Native dense search for Python

Install the matching `vpack-py` wheel into a CPython 3.12+ environment with
NumPy. The wheel contains the search code. The client needs no compiler.
The base `fast-search` package and its backend selection stay unchanged.

```python
from pathlib import Path
import numpy as np
from vpack_py import DenseIndex

index = DenseIndex(Path("articles.vpack").read_bytes(), max_threads=4)
queries = np.load("queries.npy")
ids, scores = index.search_dense(queries, k=10)
print(index.backend, index.max_threads, ids[0], scores[0])
```

With `fast-search` installed, `fast_search.backends.cpu.open_native_dense(path)`
opens the same handle. Build archives separately with `write_vpack_v3`.
The handle owns a copy of the archive and may allocate additional scan tables.
Allow memory for both the input bytes and the loaded index during construction.

- Use dense v3 `osq_2b`, `osq_4b` or `pq4d_c16`. The output IDs are vector
  positions. Match the embedding space and input width of the archive.
  Pass `query_vector_space="emb2_q512_qr_v1"` for an archive tagged
  with that 512-dimensional space. Leave it unset for untagged archives.
  Other tags and mismatches raise `ValueError`. The wheel refuses legacy
  PQ4D archives without `scale_bias_f16` when opening them.
- The wheel matches the Python CPU shortlist sizes. It recomputes float32
  scores on up to 32 extra OSQ-2b or 48 extra PQ4D candidates before
  selecting the first-stage winners. For sparse PQ4D masks it scores every
  eligible row in float32, skipping the first stage when reranking all eligible
  rows. Close scores can still reorder across CPU and NumPy implementations.
  The native tie rule also applies at the shortlist boundary, where NumPy
  partitioning can pick a different member of an exact tie.
- Pass a vector or a batch of shape `[B, dim]`. A single native call returns
  read-only NumPy int32 IDs and float32 scores of shape `[k]` or `[B, k]`.
  Scores sort descending, with smaller IDs first for ties. Nonfinite queries
  and unfilled slots return ID `-1` and score `-1e30`.
- The default depth of zero skips reranking. Set `rerank_top_r=128` to
  refine the best 128 candidates with FP16, Packed10 or Grouped9. Both k and
  depth must fit the vector count. Provide external payload bytes as
  `sidecar=` at construction when stored separately. The loader verifies
  the declared SHA-256 digest when supplied. Omit the payload for
  first-stage search only.
- Optionally pass `allow_bitset=` with exactly `ceil(N/64)` NumPy uint64
  words. The low bit in each word represents the first vector in that group.
- `backend="auto"` detects NEON on Arm64 or AVX2 on x86-64. Request
  `"scalar"` for a reference run. An unsupported explicit `"neon"` or
  `"avx2"` request falls back to scalar.
- Each handle limits its Rayon pool at open time to the smallest of four,
  `max_threads`, Rust's available parallelism (including detectable Linux
  cgroup limits), and positive `OMP_NUM_THREADS` and `RAYON_NUM_THREADS`
  limits. A single query runs on the caller. Larger batches distribute
  independent rows across the pool with the Python lock released. Set
  `return_active=True` for a third return value giving peak overlapping
  row searches during the call. The cap applies to each handle's pool.
  Concurrent single-row calls can also run on their caller threads.
  Account for those threads and other handles when budgeting CPU use.
  Open the handle after starting the process.

## Build and check

On the build machine, use stable Rust, maturin 1.12+ and Python 3.12+.
From this directory, build on each target platform. Use a compatible
manylinux builder for redistributable Linux wheels. Avoid CPU-specific
compiler flags so runtime detection can safely choose the backend.

For macOS 12 or newer, build with chained fixups. Without this linker
option, the extension can have an unaligned Mach-O string table and
fail to load on newer macOS releases. Check the final binary before
distributing each wheel.

```sh
MACOSX_DEPLOYMENT_TARGET=12.0 maturin build --locked --profile wheel \
    --out dist -i python3 -- -C link-arg=-Wl,-fixup_chains
unzip -p dist/*.whl 'vpack_py/*.so' > dist/native.so
otool -l dist/native.so | awk '/stroff/ { found=1; if ($2 % 8) exit 1 } END { if (!found) exit 1 }'
```

For Linux, build inside a manylinux environment with
`maturin build --locked --profile wheel --out dist --compatibility manylinux_2_28`.
Install one matching wheel per environment and test from this directory.

```sh
python -m pip install dist/*.whl
PYTHONPATH=../../src python -m pytest ../../tests/test_native_dense.py
```

The integration tests also need the local `fast-search` source, pytest and
a C++ compiler for the reference path. On the two benchmark Macs, run
`packages/fast-search/benchmarks/native_dense.py` through the repository's
bench worker with four CPU threads and compare each batch separately.
