# VPack search in Chrome

Run from the repository root after installing the workspace packages. This local demo searches one dense VPack v3 file. The native [web_search pipeline](../../../../docs/benchmarks/vpack_profiles.md#web-search-with-a-downloadable-index) also combines vectors with BM25 keyword results.

## Text search

```sh
.venv/bin/python packages/fast-search/examples/vpack-webgpu/serve.py --web-search --bge
```

Open the printed loopback URL and select **Search**. Chrome embeds the text with BGE Small on WebAssembly. The first launch caches the pinned browser weights and runtime. The sample uses native BGE Small document embeddings. If needed, install them with `.venv/bin/bge-small setup-weights --skip-ane`.

Use `--pack /path/to/records.vpack` for your own data. Keep any referenced refinement file next to the pack. Text mode accepts 384-dimensional BGE Small v1.5 packs labeled `BAAI/bge-small-en-v1.5`. Use `--labels /path/to/labels.json` for an array of nonempty strings in vector row order.

## Vector search

Omit `--bge` for JSON query vectors. Without a pack the server generates 4,097 vectors and a native reference query. Paste a JSON array from the model used to build the pack. If the pack declares a vector space, use a JSON object with `vectorSpace` and `embedding` fields. Row numbers start at zero.

`--web-search` selects the PQ4D/Packed10 sample or requires that format for an existing file. Omit it to use the original one-bit sample or detect either supported format in a supplied file.

## Execution and fallback

The server validates the file and serves its packed arrays. Chrome compares three warmed CPU and hardware WebGPU scans, CPU first, with the same sample input. The faster median wins for that page. CPU wins ties. The comparison includes GPU readback. A missing adapter, failed score check, unsupported pack size on the GPU, or device loss selects CPU. Use `--no-gpu` to skip GPU setup or `--gpu` to prefer WebGPU with CPU fallback.

For PQ4D, the selected backend scans the codes. JavaScript reranks the shortlist with Packed10 on CPU. This keeps the larger refinement data out of GPU memory. One-bit packs use one-bit query scoring. Browser text search needs WebAssembly SIMD even in CPU mode.

## CPU-first check

Install Chrome and make the Playwright Node package available. Run from the repository root.

```sh
.venv/bin/fast-worker run --profile bench --cpu-cores 4 -- \
  node packages/fast-search/examples/vpack-webgpu/benchmark.mjs .venv/bin/python
```

For a measured comparison, append a PQ4D/Packed10 pack path and a JSON file containing `vec` (query vectors) and `ids` (corresponding native top-ten row arrays). The script runs Chrome with GPU disabled first, then checks automatic fallback, preferred WebGPU and automatic selection. It compares returned row order across backends and checks CPU recovery after failed GPU readback. Check the reported backend before interpreting a WebGPU timing.

`serve.py` also supports RFC 9110 single-Range HTTP `206 Partial Content` requests (`Accept-Ranges: bytes`, `Content-Range`, `Content-Length`, `ETag`, `416` on invalid ranges, ignoring multi-range per S3/R2 semantics) and `--no-isolate` to serve `--bge` without COOP/COEP cross-origin isolation headers. Use `measure_baseline.mjs` to capture paired Dual-COOP Chrome baseline metrics (Pass A 1-thread with `--no-isolate`, Pass B multi-thread with COOP/COEP and `measureUserAgentSpecificMemory()`).
