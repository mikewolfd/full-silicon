# VPack Search in the Browser (WebGPU + WASM + 2-RTT Range)

Run from the repository root after installing the workspace packages. This local demo supports:

1. **Offline dense packs (`.vpack v3`):** `gw1b_fwht`, `pq4d_c16` + `Packed10`, `osq_2b`, and streaming Split `1b + 3b` `osq_4b` (`--pack`, optional `--wasm-dir`, optional `--sparse`).
2. **Mode B 2-RTT Static-CDN Range bundles (`--bundle`):** `IVF-RSLM` (`FSRSLM01`) + 2-plane sparse (`FSBM0002` / `FSSP0002`) + zero-WASM RFC-1951 `zdict_32k` text hydration (`FSTX0001 v2`), with 2-zone OPFS LRU caching (`<= 32 MiB`, `>= 10%` pinned metadata floor, automatic `32 MiB` RAM fallback) and progressive Tier-0 → Tier-1 `.fsq1` neural query encoding (`--fsq1`).
3. **Deterministic Top-`R` (`R <= 384`) WebGPU shaders:** `topk_pq4d.wgsl` and `topk_scan.wgsl` reduce GPU→CPU readback to `<= 3,088 B` (`< 4 KiB`) with exact `(desc score, asc row)` tie-breaking and live CPU failover.

## Mode B Range + Tier-1 Search

### 1. Build Safari-Safe WASM Packages (`--wasm-dir`)

Run from `packages/fast-search` (so `packages/fast-search/rust-toolchain.toml` is picked up) with `wasm32-unknown-unknown`, `wasm-bindgen-cli` (`0.2.130`), and Binaryen `wasm-opt`:

```sh
WASM_DIR="$HOME/.cache/fast-silicon/vpack-wasm-pkg"
(
  cd packages/fast-search
  RUSTFLAGS="-C target-feature=+simd128,-relaxed-simd" \
    cargo build --release --target wasm32-unknown-unknown -p vpack-wasm -p vpack-enc-wasm
  wasm-bindgen --target web --out-dir "$WASM_DIR/vpack-core" --out-name vpack_core \
    target/wasm32-unknown-unknown/release/vpack_wasm.wasm
  wasm-bindgen --target web --out-dir "$WASM_DIR/vpack-enc" --out-name vpack_enc \
    target/wasm32-unknown-unknown/release/vpack_enc_wasm.wasm
)
for f in "$WASM_DIR/vpack-core/vpack_core_bg.wasm" "$WASM_DIR/vpack-enc/vpack_enc_bg.wasm"; do
  wasm-opt -Oz --converge --strip-debug --strip-producers --enable-simd --disable-relaxed-simd "$f" -o "$f"
done
# Optional: pre-compress static whole-file assets for transparent `Content-Encoding: br` serving
# brotli -q 11 -f "$WASM_DIR"/vpack-*/*.{wasm,js}
```

For smaller Mode B-only deployments, build `vpack-wasm` with `--no-default-features --features sharded` (omits offline `.vpack v3` scorers).

### 2. Pack a Range Bundle Aligned to the `.fsq1` Query Encoder

The cached Tier-1 encoder under `$HOME/.cache/fast-silicon/web-query-encoder/` contains:

- `champion_bge_4l_h384_256d.fsq1` (+ `.br`, `10.75 MB`) — 4-layer 384D Transformer query encoder (`outputDim: 256`, embedded 30.5K BGE WordPiece `FSWP0001` — no external tokenizer needed) distilled from `pplx-embed-v1-0.6b` (`1024D`) projected through `univ_query_pca_256d.fspca`.
- `univ_query_pca_256d.fspca` (+ `.br`) — uncentered orthonormal `1024 → 256` projection basis (`centered: false`, `l2Normalize: true`, `sha256:3e3e14e5...`).
- `tier0_safe_qe_lut_max.fslut` (+ `.br`) — optional SAFE-QE `LUT-max` expansion table for `FSSP0002` sparse bundles (`FSBM0002` bundles need no external LUT or tokenizer).
- `champion_fsq1_parity.json` — 8-query reference oracle for `chaos_e2e.mjs --parity`.

**Vector-space pairing rule:** Because `champion_bge_4l_h384_256d.fsq1` already emits **256D** embeddings in the `univ_query_pca_256d.fspca` space, pre-project `1024D` `pplx-embed-v1-0.6b` document vectors with that basis and pass `target_dim=None` to `pack_range_bundle(...)` (so `ivf_rslm.meta.bin` stores `inputDim == dim == 256` directly without an extra runtime projection matrix):

```python
from pathlib import Path
from fast_search.range_bundle import pack_range_bundle
from fast_shared.web_query_export import load_univ_pca_basis, project_univ_query_pca_l2

enc_dir = Path.home() / ".cache/fast-silicon/web-query-encoder"
basis, _ = load_univ_pca_basis(enc_dir / "univ_query_pca_256d.fspca")
docs_256 = project_univ_query_pca_l2(docs_1024_pplx, basis)  # [N, 256] float32, L2-normalized

pack_range_bundle(
    docs_256,
    texts,
    out_dir="/path/to/range_bundle",
    nlist=4096,            # e.g. 256 for 50K docs, 4096 for 1M+ docs
    codec="osq_2b",        # or "osq_4b"
    target_dim=None,       # docs are already in the 256D .fsq1 query space
    sparse_leg="fsbm0002", # or "fssp0002" (with SparseInvertedIndex)
    text_codec="deflate-raw-zdict",
    text_docs_per_frame=8,
)
```

### 3. Serve Locally (or Upload to Any Static CDN / R2 Bucket)

Serve the packed bundle together with the compiled WASM directory and `.fsq1` encoder (binaries stay outside git and are mounted dynamically; sibling `.br` files are served transparently on whole-file GETs only, never on Range shard requests):

```sh
.venv/bin/python packages/fast-search/examples/vpack-webgpu/serve.py \
  --bundle /path/to/range_bundle \
  --wasm-dir "$HOME/.cache/fast-silicon/vpack-wasm-pkg" \
  --fsq1 "$HOME/.cache/fast-silicon/web-query-encoder/champion_bge_4l_h384_256d.fsq1"
```

`search_worker.js` runs inside a Dedicated Web Worker (`type: "module"`, zero `SharedArrayBuffer` / `COOP` requirement, Safari `16.4+` and Chrome safe):

- **RTT 0 + RTT 1 cold startup:** fetches `range_manifest.json` and pinned metadata (`ivf_rslm.meta.bin`, `sparse.meta.bin`, `text.meta.bin` with `zdict_32k`), unlocking Tier-0 lexical/sparse search immediately.
- **Background Tier-1 upgrade:** lazily loads `vpack-enc.wasm` and streams the `.fsq1` encoder (dropping the JS wire buffer immediately after instantiation) to upgrade seamlessly to 256D hybrid `TMM+CC` search.
- **Per-query 2-RTT execution:** RTT #1 fetches coalesced single-Range `ivf_rslm.clusters.bin` and `sparse.postings.bin` slices (`< 16 KiB` gap merge, `<= 16` parallel single-Range GETs, `If-Range` strong ETag verification); RTT #2 fetches unique `FSTX0001` frames and inflates them with native `DecompressionStream("deflate-raw")`.

## Offline Text Search (Legacy BGE Demo)

```sh
.venv/bin/python packages/fast-search/examples/vpack-webgpu/serve.py --web-search --bge
```

Open the printed loopback URL and select **Search**. Use `--pack /path/to/records.vpack` for your own data and `--labels /path/to/labels.json` for row-ordered strings.

## Offline Vector Search

Omit `--bge` for JSON query vectors (standalone mode imports neither `fast_bge_small` nor `fast_shared`/`mlx`). Without `--pack` or `--bundle`, the server generates 4,097 vectors and a native reference query. Pass `--web-search` for PQ4D/Packed10 or omit it for one-bit (`gw1b_fwht`). Passing `--wasm-dir` also enables `osq_2b` and streaming Split-OSQ-4b (`osq_4b`, exposing `/pack.stream.vpack` alongside `/pack.vpack`).

## Execution, Fallback & Range Serving

- **2-Pass Top-`R` WebGPU & CPU failover:** `vpack.js` validates GPU Top-`R` scores against CPU (`<= 2e-5`) and races 3 warmed scans CPU-first (including `mapAsync` readback). Missing adapters, failed parity checks, unsupported limits, mid-query readback errors, or device loss fail over to CPU without reloading the pack.
- **RFC 9110 Range & Brotli safety:** `serve.py` serves strong quoted SHA-256 `ETag` headers, `Accept-Ranges: bytes`, `If-Range` (`200` on mismatch), `206`, `416`, and `--no-isolate` (`COOP/COEP` off). Pre-compressed `.br` siblings are served transparently (`Content-Encoding: br`) **only** for whole-file non-Range GETs — never on HTTP Range shard payloads or requests containing a `Range` header.

## CPU-First Verification

```sh
.venv/bin/fast-worker run --profile bench --cpu-cores 4 -e TMPDIR=/private/tmp -- \
  node packages/fast-search/examples/vpack-webgpu/benchmark.mjs .venv/bin/python
```

For the 4-pass real-browser Chromium (dual COOP/COEP + fault/sentinel chaos) and WebKit E2E suite (pass all asset paths via CLI flags; see `--help`):

```sh
.venv/bin/fast-worker run --profile bench --cpu-cores 4 -e TMPDIR=/private/tmp \
  -e NODE_PATH="$HOME/.cache/fast-silicon/pw-node/node_modules" -- \
  node packages/fast-search/examples/vpack-webgpu/chaos_e2e.mjs .venv/bin/python \
    --bundle /path/to/range_bundle --wasm-dir /path/to/wasm_pkg \
    --fsq1 /path/to/encoder.fsq1 --parity /path/to/parity.json \
    --out /path/to/receipt_3b_chaos_e2e.json
```

## Worker recovery test

`test_worker_recovery.mjs` builds two tiny collections with different winners for the same
query. It tests interrupted loads, corrupt metadata, cache errors and queued retries
in Chromium and WebKit. It checks that failed loads cancel parallel downloads, only
successful loads announce readiness, and an old encoder stops reporting progress
when the collection changes. The test uses real search WASM and a
stand-in for the optional neural encoder. Each collection change unloads the previous
encoder. Load it again for the new collection if needed.

Run from the repository root with the Python workspace, Playwright for Node and its
browsers installed. Use a web-target `wasm-bindgen` build of `vpack-wasm` with both
default features enabled. Its output directory should contain `vpack_wasm.js` and
`vpack_wasm_bg.wasm`. Set `CHROME_BIN` to select a local Chrome executable.

```sh
.venv/bin/fast-worker run --profile cpu --pausable --cpu-cores 2 \
  -e PYTHON="$PWD/.venv/bin/python" -- "$(command -v node)" \
  packages/fast-search/examples/vpack-webgpu/test_worker_recovery.mjs /path/to/wasm-output
```
