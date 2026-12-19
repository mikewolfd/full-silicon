# fast-search

Cross-platform compressed vector, IVF, MaxSim, lexical BM25, PoTAS, and hybrid retrieval engine (`.vpack v3`, `ivf_mmap_v1`, `OSQ-2b/4b`, `PQ4D-C16`, `GW1B`, `E8-2b`, `L5-R4`, `Packed10`, `Grouped9`, `Adaptive z*sigma`) with runtime-compiled C++17 SIMD (`NEON` / `AVX2` / `AVX-512` / portable) and optional Apple Silicon Metal acceleration.

## Install

```bash
# Cross-platform CPU-only (Linux x86_64/ARM64 or macOS — numpy only, zero MLX)
pip install -e packages/fast-search

# With optional Apple Silicon Metal GPU acceleration
pip install -e "packages/fast-search[metal]"
```

## Quickstart

```python
import numpy as np
import fast_search

docs = np.random.default_rng(0).standard_normal((10_000, 384)).astype(np.float32)
qs = np.random.default_rng(1).standard_normal((4, 384)).astype(np.float32)

# Preset-driven index selection
profile = fast_search.vpack_profile("web_search")
idx = fast_search.OsqIndex.build(docs, codec="osq_4b")
ids, scores = idx.search_dense(qs, k=10)

# CLI
# fast-search isa
# fast-search profiles
# fast-search inspect path/to/index.vpack
```

## Package Layout

- `fast_search.vpack` — `.vpack v3` (`RFVP0001`) compressed container writer, mmap reader, and Metal/CPU search kernels
- `fast_search.ivf` — Sublinear `IVFPQ4DIndex` and `IVFMaxSimIndex` (`ivf_mmap_v1`)
- `fast_search.profiles` — Named hardware- and scale-calibrated retrieval presets (`VPACK_PROFILES`, `vpack_profile`)
- `fast_search.index` — `CompactRetrievalIndex` (`INT8`, `MRL+INT8`, `Binary+INT8`, `MaxSim`) and unified index builders
- `fast_search.hybrid` — `BM25Index`, `MmapTextStore`, `HybridRetrievalPipeline`, `TMM+CC` / `RRF` fusion, and contextual subchunking
- `fast_search.bm25_wire` / `fast_search.sparse_v2` / `fast_search.seekable_text` — 2-plane RGP-reordered lossless BM25 (`FSBM0002`), learned-sparse v2 (`FSSP0002`), compact BPE (`FSBPE001`), SAFE-QE `StaticLutExpander`, and zero-WASM RFC-1951 `zdict32k` seekable text (`FSTX0001 v2`)
- `fast_search.range_bundle` — Static-CDN 2-RTT HTTP Range bundle packer & reader (`pack_range_bundle`, `RangeBundleReader`, `FSRSLM01` `IVF-RSLM` + `delta_rad` + `nprobe="auto"`)
- `fast_search.potas` — Zero-reindex post-hoc tail score alignment (`PoTASCalibrator`)
- `fast_search.codecs.*` — `common`, `osq`, `pq4d`, `pq4d_builder`, `gw1b`, `e8`, `e8_metal`, `e8q_c4`, `l5`, `packed10`, `grouped9`, `adaptive_rescore`
- `fast_search.backends.*` — `isa`, `cpu`, `bm25_cpp`, `ivf_native`, `ivf_metal`, `metal_topk`, `metal_d8`
- `examples/vpack-webgpu/` — Browser Dedicated Worker + OPFS + 2-RTT Range + Top-`R` WebGPU demo & `.fsq1` build/pack/serve guide ([README](examples/vpack-webgpu/README.md))
- `crates/` — Shared `#![no_std]` Rust retrieval core (`vpack-core`), opt-in Python CPU wheel (`vpack-py`), and Safari-safe WASM crates (`vpack-wasm`, `vpack-enc-wasm`)
