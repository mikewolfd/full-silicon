# `vpack-rs` Architecture & Migration Plan: One Shared Rust Retrieval Core

Status: Proposed (Implementation-Ready Architecture Plan)
Target Workspace: `packages/fast-search/`
Minimum Supported Rust Version (MSRV): Rust `1.85` (Edition `2024`, pinned via `packages/fast-search/rust-toolchain.toml`)
Standards Baseline: Microsoft Pragmatic Rust Guidelines (`2026-02-21` compliance)

---

## 1. Executive Summary & Problem Statement

`packages/fast-search/src/fast_search/backends/cpu.py` has grown to **26,362 lines** of Python-embedded C++17 source strings compiled on-the-fly via `subprocess` + `ctypes`. Meanwhile, retrieval logic is duplicated across four incompatible surfaces:

1. **Python + embedded C++17 (`cpu_kernels.py`, `_vpack_*.py`, `vpack_ivf.py`, `hybrid_retrieval.py`)**: runtime C++ compiler dependency, slow multi-ISA x86 build orchestration (`build_multi_isa_x86_shared_lib`), and high Python/ctypes wrapper latency per query (`+63 us` live search tax that caused Part A of `fs-1wz7` segmented IVF delta search to miss its `<= 1.05x` gate at `1.067x–1.29x`, plus `O(Q_toks * N_docs)` Python scatter overhead in `fs-j673` `IVFMaxSimIndex`).
2. **Browser JavaScript (`packages/fast-search/examples/vpack-webgpu/vpack.js`)**: 340 lines of hand-maintained scalar JS with manual FP16 decoding, no SIMD128 FastScan, no `BM25`, and a separate `index.json` + sidecar loader that drifts from `.vpack v3`.
3. **Native C++ Consumers (SereneDB and native apps)**: cannot embed `fast-shared` without dragging in a Python interpreter and NumPy runtime.
4. **Low-RAM Archive Serving (1.49M-record legislative/document archives)**: Python object heap overhead and GC pressure inflate idle RSS even when vectors and text (`MmapTextStore`, `fs-xa2r`) live in read-only `mmap` files.

**Goal:** Build a single pure-Rust retrieval workspace under `packages/fast-search/` that guarantees **100% byte-for-byte binary compatibility** with existing `.vpack v3` (`RFVP0001`) and `ivf_mmap_v1` (`FSIVFPQ1` / `FSIVFMS1`) files, matches or beats existing C++17 ARM NEON throughput (`>= 0.98x` paired ABBA across `B=1..64`), slashes `B=1` Python wrapper overhead below `3 us`, and powers four targets from one verified core:

| Target Artifact | Crate | Consumer | Key Unlock |
| --- | --- | --- | --- |
| Python `abi3` wheel (`vpack_rs`) | `vpack-py` (`PyO3` + `maturin`) | `fast-shared` CPU path | Single FFI crossing (`< 3 us`), GIL released during `rayon` search, zero runtime C++ toolchain |
| Browser WASM + SIMD128 module | `vpack-wasm` (`wasm-bindgen`) | `examples/vpack-webgpu` & static archive web UIs | Replaces `vpack.js` CPU path with `i8x16.swizzle` FastScan + `Packed10` rerank + `BM25` |
| C99 static/shared library + `vpack.h` | `vpack-ffi` (`cbindgen`) | SereneDB (C++) & native macOS/Linux apps | Zero-Python embedding with strict DLL-state isolation |
| Standalone HTTP/JSON search daemon | `vpack-server` (`axum` + `hyper`) | 1.49M-record local archive serving | `< 20 MB` runtime RSS overhead over `mmap` working set |

---

## 2. Explicit Boundary: What Stays in Python vs. What Moves to Rust

`vpack-rs` replaces **CPU retrieval, indexing, binary container I/O, lexical BM25, and late text lookup** — never Metal/MLX GPU kernels or orchestration tooling.

| Subsystem | Owner | Rationale |
| --- | --- | --- |
| CPU codecs (`FWHT`, `PQ4D`, `OSQ-2b/4b`, `GW1B`, `E8-2b`, `L5-R4`, `Packed10`, `Grouped9`) | **Rust (`vpack-core`)** | Single SIMD implementation across NEON, AVX2/AVX-512, WASM SIMD128, and scalar |
| Sublinear CPU `IVFPQ4D + mu_c + SOAR`, fused delta buffer, SPFresh/LIRE split-merge | **Rust (`vpack-core`)** | Eliminates `fs-1wz7`'s `+63 us` Python wrapper tax and unifies `fs-uifq`/`fs-0ryj` |
| CPU `WARP_SELECT` MaxSim (`fs-j673`) & `BM25 MaxScoreBulkScorer` (`fs-p12t`) | **Rust (`vpack-core`)** | Eliminates Python token scatters, query re-packing, and C++ string maintenance |
| Zero-copy `.vpack v3` / `ivf_mmap_v1` / `MmapTextStore` / `F_NOCACHE` `pread` | **Rust (`vpack-core`)** | Validated bounds/alignment, zero UB, shared across Python/WASM/C++/Daemon |
| MLX / Metal GPU kernels (`vpack_compressed.py` Metal, `_vpack_ivf_metal.py`, `l5_metal.py`, `_vpack_e8_encode_metal.py`) | **Python (stays)** | Tightly coupled to `mlx.fast.metal_kernel` and MLX unified memory graphs |
| Encoder / LLM / VLM / OCR / Decision packages (`fast-bge-small`, `fast-pplx`, `fast-gemma4`, `fast-qwen3/4`, `fast-ocr`, `fast-decision-models`) | **Python (stays)** | MLX / Core ML / ANE model runtimes and QLoRA/GRPO training loops |
| Job scheduler (`packages/fast-worker`) | **Python stdlib (stays)** | Hard repo invariant: zero third-party deps, `import fast_worker < 10 ms` |
| Standard benchmark & verification harnesses (`scripts/benchmark_*.py`, `pytest`) | **Python (stays)** | Paired ABBA validation across Python, C++17, Rust, and Metal baselines |

### Monorepo Workspace Integration (`pyproject.toml`)

`packages/fast-search/` is already a standalone Python package (`packages/fast-search/pyproject.toml`) declared in root `pyproject.toml` via `[tool.uv.workspace] members = ["packages/*"]` and `[tool.uv.sources] fast-search = { workspace = true }`.

- **Required config in Wave R0:** `packages/fast-search` **MUST stay** in root `pyproject.toml` `[tool.uv.workspace]` (never exclude it, or `uv sync` will fail to resolve `fast-search = { workspace = true }`). Isolate the Rust Cargo crates under `packages/fast-search/crates/` (with `packages/fast-search/Cargo.toml` and `packages/fast-search/rust-toolchain.toml` coexisting cleanly alongside `packages/fast-search/pyproject.toml`). Build `vpack-py` as an opt-in wheel via `maturin develop --release -m packages/fast-search/crates/vpack-py/Cargo.toml`, OR wire an explicit workspace member to `packages/fast-search/crates/vpack-py` once prebuilt wheels and `pyproject.toml` (`build-backend = "maturin"`) are active in CI.
- `fast-search` (and `fast-shared` via its shims) treats `vpack_rs` as an optional native acceleration module (`importlib` lazy load) until Wave R3 cutover, preserving pure-Python + NumPy fallback on unsupported targets.

---

## 3. Binary Format & Numerical Parity Contract (100% Backward Compatible)

`vpack-core` MUST read every existing container produced by `fast-shared` without re-indexing, and write containers that existing Python readers open cleanly.

### 3.1 `.vpack v3` Container (`RFVP0001`, `schemaVersion = "3"`)

Reference: `packages/fast-search/src/fast_search/vpack.py` (`write_vpack_v3`, `open_vpack_v3_mmap`).

```text
Offset 0..8:                   Magic ASCII bytes b"RFVP0001"
Offset 8..16:                  header_len: u64 little-endian (> 0, 16 + header_len <= file_len)
Offset 16..16+header_len:      Compact UTF-8 JSON header (sort_keys=True, separators=(",", ":"))
Offset align64(16+header_len): 64-byte-aligned contiguous binary sections
```

Mandatory reader validation invariants (fail-closed before creating any typed slice view):
1. Reject symlinks (`O_NOFOLLOW`) and non-regular files.
2. Validate `schemaVersion == "3"`, `nClusters == 0`, `dimensions >= 128 && dimensions % 128 == 0`, and non-negative counts (`uniqueVectorCount`, `docCount`, `mappedResourceCount`, `maxRid`, `fwhtSeed`).
3. Verify every declared section satisfies `offset >= header_end`, `offset % align == 0` (64B written; 4B/2B minimum per dtype), `offset + nbytes <= file_len`, `nbytes >= expected_bytes`, and **pairwise non-overlapping byte intervals** (sorted sweep).
4. Support both `ridLayout = "explicit"` (`rid_offsets_u32`, `rids_u32`, `rid_to_vidx_u32`) and `ridLayout = "identity"` (omits redundant `rids_u32` and dense `rid_to_vidx_u32`).
5. Support all existing codecs plus new `osq_2b` / `osq_4b` (`fs-m6ie`) and optional `sigma_u8` (`fs-gwr8`):
   - `gw1b_fwht`: `codes_u32 [N, D/32]`, `norms_f16 [N]` (`norm < 0.0` zero-norm sentinel).
   - `pq4d_c16`: `codes_u32 [N, D/32]`, `codebook_f32 [16, 4]`, optional `scale_bias_f16 [N, 2]`.
   - `e8_2b`: `codes_u32 [N, D/16]`, `scale_bias_f16 [N, 2]`.
   - `l5_r4`: `codes_u32 [N, 11 * (D/128)]`, `scale_bias_f16 [N, 2]`, optional `l5CompandMode`.
   - `e8q_c4`: dense-only `codes_u32 [N, D/64]`, `scale_bias_f16 [N, 2]`.
   - `osq_2b` (additive codec): `codes_u8 [n_blocks, D/4, 32]` (transposed 2D-pair FastScan blocks) + `scale_bias_f16 [N, 2]` (`260 B/vec` @ 1024D).
   - `osq_4b` (additive codec): `codes_u8 [N, D/2]` (32-dim lane-aligned SDOT nibbles) + `scale_bias_f16 [N, 2]` (`516 B/vec` @ 1024D).
   - Refinement stores (inline or content-addressed sidecar with `sha256:` verification): `rerank_f16` (`<stem>.rerank.f16`), `rerank_p10` (`<stem>.<sha>.p10`: `high: i8[N,D]`, `low: u8[N,D/4]`, `scales: f16[N]`), `rerank_g9` (`<stem>.<sha>.g9`: `high: i8[N,D]`, `low: u8[N,D/8]`, `scales: f16[N,D/16]`).
   - Optional `sigma_u8 [N]` section (`fs-gwr8`, `< 0.8%` size overhead) storing quantized per-vector residual standard deviation for calibrated adaptive `z * sigma` re-scoring.

### 3.2 `ivf_pq4d_mmap_v1` (`FSIVFPQ1`) & `ivf_maxsim_mmap_v1` (`FSIVFMS1`)

Reference: `packages/fast-search/src/fast_search/ivf.py` (`save_mmap`, `load_mmap`).

- Directory containing `manifest.json` (`schemaVersion = "1"`, `format = "ivf_pq4d_mmap_v1"` or `"ivf_maxsim_mmap_v1"`, `alignment = 64`), `index.bin`, and optional `rerank.f16`.
- Every shard begins with a 64-byte zero-padded magic header (`b"FSIVFPQ1"` or `b"FSIVFMS1"`), followed by 64-byte-aligned sections described by `{offset, nbytes, dtype, shape}` in `manifest.json`.
- `ivf_pq4d_mmap_v1` sections: `centroids_f32`, `mu_f32`, `codebook_f32`, `packed_blocks [total_blocks, D/8, 32]`, `list_block_offsets [nlist+1]`, `list_sizes [nlist]`, `slot_doc_ids [total_blocks*32]`, `slot_vec_idx [total_blocks*32]`, `slot_scale_bias_f16 [total_blocks*32, 2]`, `vec_to_slot [N]`, `doc_ids_i64 [N]`, plus optional `cluster_mu_c_f32 [nlist, D]` and `soar_lambda` metadata for `fs-uifq` (backward-compatible: absent -> global `mu_f32` path).
- `ivf_maxsim_mmap_v1` sections: `centroids_f32`, `mu_f32`, `codebook_f32`, `codes_u32`, `scale_bias_f16`, `doc_offsets_i32`, `doc_ids_i64`, `centroid_doc_offsets_i32`, `centroid_doc_ids_i32`, plus optional `WARP` centroid-residual tables (`fs-j673`).

### 3.3 `MmapTextStore` (`fs-xa2r`) & `BM25` CSR + Block-Max (`fs-p12t`)

- **`MmapTextStore`**: Directory or paired files (`texts.bin` contiguous UTF-8 bytes + `offsets.u64` length `N + 1`, 64-byte aligned, magic `b"FSTXTS01"`). Supports zero-copy `&str` slice lookups by doc ID (`< 50 us` for top-20) without materializing `N` heap strings (`~2 GB -> ~8 MB` at 1M records).
- **`BM25` CSR + Block-Max (`b"FSBM2501"`)**: Term dictionary (sorted UTF-8 FST or packed hash table), CSR `term_offsets_u64`, `posting_doc_ids_u32`, `posting_scores_f32`, 128-doc `block_max_scores_f32`, and optional `doc_offsets_i32` for multi-window documents.

### 3.4 Mathematical & Edge-Case Invariants

Every Rust kernel MUST satisfy these exact parity contracts against the Python/C++17 oracle:
1. **Bit-exact `fwht128x2` Rademacher signs:** `make_fwht_signs(dim, seed)` in `_vpack_common.py` uses NumPy's `PCG64` seeded via `SeedSequence(seed)` drawing `rng.choice([-1.0, 1.0], size=(dim,))` twice (`r1`, then `r2`). `vpack-core` MUST implement the exact NumPy `SeedSequence` + `PCG64` `buffered_uint8` / `random_integers` sequence (verified by golden SHA-256 test vectors across `dim in {128, 384, 512, 768, 1024, 1536}` and `seed = 2026`), so existing `.vpack v3` files rotate identically without re-encoding!
2. **Zero-norm document sentinel:** `scale = 0.0, bias = +1.0` (`bias > 0.0` in FP16) yields exact `0.0f32` for any finite query (and `NaN` for non-finite queries).
3. **Zero-norm query offset:** `q_const = (0.5 if ||q||^2 < 1e-12 else 1.0) - 0.5 * ||q - mu||^2`.
4. **`NaN` & `Inf` propagation:** Non-finite queries return `NaN` on allowed entries in dense scoring, `-1e30f32` on disallowed entries, and `(-1, -1e30f32)` across all `k` slots in Top-K. Docs with `NaN` metadata are skipped by Top-K.
5. **Deterministic tie-breaking:** Higher `f32` score wins; exact ties break by smaller `i32` doc ID (`(-score, id)`).
6. **Filter bitset layout:** Little-endian `u64` words of length `(N + 63) / 64`, bit `i` set iff `(words[i >> 6] >> (i & 63)) & 1 == 1`. Zero disallowed IDs may ever leak.

---

## 4. Crate & Workspace Architecture (`packages/fast-search/`)

Following Microsoft Pragmatic Rust Guidelines (`M-SMALLER-CRATES`, `M-FEATURES-ADDITIVE`, `M-OOBE`, `M-AVOID-STATICS`, `M-TYPES-SEND`, `M-DONT-LEAK-TYPES`), the workspace is split into focused crates with clean dependency direction:

```text
packages/fast-search/
├── Cargo.toml                       # Virtual workspace + shared [workspace.lints] & release profiles
├── rust-toolchain.toml              # Pins Rust 1.85+ with rustfmt, clippy, wasm32-unknown-unknown
├── crates/
│   ├── vpack-core/                  # Pure Rust (#![no_std] + alloc core; additive std/mmap/rayon/accelerate)
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs               # Crate docs (M-MODULE-DOCS), explicit pub exports (M-NO-GLOB-REEXPORTS)
│   │       ├── error.rs             # Canonical Error structs + Backtrace + is_*() (M-ERRORS-CANONICAL-STRUCTS)
│   │       ├── io.rs                # Mockable IoBackend enum: Native (mmap/pread/F_NOCACHE) | Mock (M-MOCKABLE-SYSCALLS)
│   │       ├── format/
│   │       │   ├── vpack_v3.rs      # RFVP0001 zero-copy parser/writer + sidecar SHA-256 verification
│   │       │   ├── ivf_mmap.rs      # FSIVFPQ1 / FSIVFMS1 manifest + 64B shard parser/writer
│   │       │   ├── text_store.rs    # MmapTextStore (texts.bin + u64 offsets, fs-xa2r)
│   │       │   └── view.rs          # Validated aligned byte-slice -> &[T] via bytemuck (zero UB, Miri-checked)
│   │       ├── fwht.rs              # Bit-exact NumPy PCG64 signs + 2-pass block-128 FWHT
│   │       ├── topk.rs              # Deterministic MinTopK ((-score, id), NaN-skipping) + allow_bitset helpers
│   │       ├── simd/
│   │       │   ├── mod.rs           # Safe runtime dispatcher + HAL (M-OOBE, scalar oracle always compiled)
│   │       │   ├── scalar.rs        # Reference portable scalar kernels (also Miri verification target)
│   │       │   ├── aarch64.rs       # ARM NEON: vqtbl1q_u8, vdotq_s32, vcntq_u8, f16<->f32
│   │       │   ├── x86_64.rs        # Runtime-dispatched AVX2+F16C, AVX2-VNNI, AVX-512 BW/VNNI/VPOPCNTDQ
│   │       │   └── wasm32.rs        # WASM SIMD128: i8x16_swizzle FastScan, i32x4_dot_i16x8, i8x16_popcnt
│   │       ├── codecs/
│   │       │   ├── pq4d.rs          # PQ4D-C16 FastScan + 6/7/8-bit LUT + exact FP32 polish
│   │       │   ├── osq.rs           # OSQ-2b (260 B/v FastScan) & OSQ-4b (516 B/v SDOT, fs-m6ie)
│   │       │   ├── gw1b.rs          # GW1B 1-bit & 4-bit query Hamming/bitplane scorers
│   │       │   ├── e8.rs            # Conway-Sloane E8-2.0b & E8Q-C4 algebraic lattice codecs
│   │       │   ├── l5.rs            # L5-R4 32D lattice codec + companding LUTs
│   │       │   └── refinement.rs    # Exact FP16, Packed10 (10-bit), Grouped9 (9-bit) Stage-2 scorers
│   │       ├── ivf/
│   │       │   ├── index.rs         # IVFPQ4DIndex + unnormalized mu_c + SOAR spilling (fs-uifq)
│   │       │   ├── planner.rs       # Cardinality-aware filtered IVF + per-list bitset popcnt + FP16 crossover (fs-0ryj)
│   │       │   ├── delta.rs         # Fused zero-tax segmented append-only micro-delta + SPFresh/LIRE split-merge (fs-1wz7)
│   │       │   └── blas.rs          # Optional Accelerate cblas_sgemm / portable GEMM for coarse centroid routing
│   │       ├── maxsim/
│   │       │   └── warp.rs          # WARP_SELECT dynamic missing-token imputation + implicit residual scoring (fs-j673)
│   │       ├── bm25/
│   │       │   └── maxscore.rs      # Windowed L1-TAAT MaxScoreBulkScorer (W=1024) + filtered/multi-window (fs-p12t)
│   │       └── rescore.rs           # Calibrated adaptive z*sigma stopping + F_NOCACHE pread batch prefetch (fs-gwr8)
│   ├── vpack-py/                    # PyO3 + maturin abi3 Python extension wheel (`vpack_rs`)
│   │   ├── Cargo.toml
│   │   ├── pyproject.toml           # maturin PEP 517 build config (abi3-py312)
│   │   └── src/lib.rs               # Single-FFI-crossing query APIs, zero-copy NumPy views, py.allow_threads
│   ├── vpack-wasm/                  # wasm-bindgen browser package (replaces examples/vpack-webgpu/vpack.js)
│   │   ├── Cargo.toml
│   │   └── src/lib.rs               # JS/TS bindings: FastScan + Packed10 + BM25 + hybrid RRF + WebGPU fallback hook
│   ├── vpack-ffi/                   # C99 ABI library (`libvpack.{a,dylib,so}`) + cbindgen `include/vpack.h`
│   │   ├── Cargo.toml
│   │   ├── cbindgen.toml
│   │   ├── include/vpack.h          # Checked-in generated header verified in CI
│   │   └── src/lib.rs               # Portable #[repr(C)] API, catch_unwind boundary, zero leaked Rust types
│   └── vpack-server/                # Optional thin standalone HTTP/JSON archive search daemon
│       ├── Cargo.toml               # axum + hyper + tokio + mimalloc (M-MIMALLOC-APPS) + tracing
│       └── src/main.rs              # 1.49M-record archive + MmapTextStore (< 20 MB overhead)
└── benches/                         # Criterion / Divan microbenchmarks (profile.bench debug = 1, M-HOTPATH)
```

### 4.1 `vpack-core`: Pure Rust Foundation

- **Additive Cargo features (`M-FEATURES-ADDITIVE`):**
  - Default features: `["std", "mmap", "rayon"]` (works out of the box on macOS/Linux/Windows, `M-OOBE`).
  - `default-features = false` builds `#![no_std]` + `alloc` (required by `vpack-wasm` and embedded targets — NEVER define a `no-std` feature!).
  - `std`: enables `std::io`, `std::error::Error`, `std::backtrace::Backtrace`, and OS feature detection.
  - `mmap` (implies `std`): enables `memmap2` read-only mappings, `madvise`, `O_NOFOLLOW`, and `F_NOCACHE` / `pread`.
  - `rayon` (implies `std`): enables parallel query-tiled (`Q >= 4`) and doc/block-parallel (`B=1..3`) execution with explicit `ThreadPool` or scoped worker cap honoring `OMP_NUM_THREADS`, Linux cgroup v1/v2 quotas, and macOS P-core counts (`hw.perflevel0.physicalcpu` — never assuming E-cores exist on M5 Pro/Max!).
  - `accelerate` (macOS-only additive opt-in): links Apple `Accelerate.framework` for `cblas_sgemm` on coarse centroid routing (`Q @ centroids^T`) and large-batch FWHT. Ignored cleanly on non-macOS targets so `cargo hack --feature-powerset check` passes everywhere.
  - `test-util`: exposes `MockIo` and deterministic fault-injection hooks (`M-TEST-UTIL`).
- **Zero-copy `mmap` views without UB (`M-UNSAFE`, `M-UNSOUND`):**
  - All on-disk types (`f32`, `u32`, `i32`, `i64`, `u16`, `u8`, `i8`) are `bytemuck::Pod` (little-endian checked via `#[cfg(target_endian = "little")]` or explicit conversion).
  - `MmapView` validates alignment (`ptr as usize % align_of::<T>() == 0`), bounds (`offset + nbytes <= len`), and non-overlap once at open time inside `format/view.rs`, then exposes safe `&[T]` slices.
  - Every `unsafe` block is isolated to `format/view.rs`, `io.rs`, and `simd/{aarch64,x86_64,wasm32}.rs`, documented with `// SAFETY:` comments (`clippy::undocumented_unsafe_blocks = "warn"`), and tested under `cargo miri test` (using the scalar HAL and aligned in-memory buffers).
- **Fused zero-tax segmented IVF delta buffer (solving `fs-1wz7`):**
  - Stage-0 of `fs-1wz7` proved that a Python-wrapped live micro-delta buffer made 250-row appends `12x–152x` faster (`< 1 ms`), but added `+63 us` per query in Python/ctypes dispatch (`1.067x–1.29x` live search regression).
  - In `vpack-core/src/ivf/delta.rs`, `IvfPq4dIndex` holds the immutable `mmap`/aligned main shard alongside an in-memory contiguous FP16/FP32 micro-delta slab (`capacity <= 4096` rows, `RwLock`/epoch snapshot for lock-free concurrent readers).
  - During a **single** `IvfPq4dIndex::search` call, the main-shard FastScan top-`k` heap and the NEON/AVX2 micro-delta exact dot scan share the SAME stack `MinTopK` heap with zero extra FFI call, zero NumPy array allocations, and zero heap merge copy — reducing live delta overhead from `+63 us` to **`< 2 us`** (`<= 1.01x` steady-state search latency)!
  - Compaction uses over-provisioned per-list tail slack blocks + SPFresh/LIRE local 2-means split-merge + 15 ms centroid refresh (Stage-0 verified `89.65%` recall recovery under 5x skewed growth at `19.9%` of full rebuild cost).
- **Mockable `F_NOCACHE` + `pread` I/O (`M-MOCKABLE-SYSCALLS`, `fs-gwr8`):**
  - `IoBackend` is a crate-private enum (`Native(NativeIo)` | `#[cfg(feature = "test-util")] Mock(MockIo)`), enabling deterministic unit tests of `F_NOCACHE` fallback, short `pread` reads, `EIO` errors, and adaptive `z * sigma` early-exit page counts without touching disk.
  - On macOS, cold rerank descriptors call `fcntl(fd, F_NOCACHE, 1)` (`48`) and `F_RDAHEAD = 0` so random candidate `pread`s never pollute UMA/UBC page cache.

### 4.2 SIMD Architecture & Apple Accelerate

| Architecture | Target Feature / Detection | `PQ4D` / `OSQ-2b` FastScan | `OSQ-4b` / `INT8` SDOT | `GW1B` Popcnt | FP16 Decode / Dot |
| --- | --- | --- | --- | --- | --- |
| **Apple Silicon / ARM64** | Compile-time `neon` + `dotprod` (+ runtime `is_aarch64_feature_detected!("fp16")` on Linux ARM64) | 4-query-tiled `vqtbl1q_u8` + `vaddw_u8` (`uint16x8_t`, chunked flush for `D > 1024`) | 4-query-tiled `vdotq_s32` (zero shuffle, zero sub in inner loop) | `vcntq_u8` + `vpaddlq_u8` | `vcvt_f32_f16` + `vfmaq_f32` (4-doc interleaved + prefetch) |
| **x86_64** | Single binary + runtime `is_x86_feature_detected!` (`avx512bw`/`vnni`/`vpopcntdq` -> `avx2`+`fma`+`f16c` -> `ssse3`) | `_mm256_shuffle_epi8` / `_mm512_shuffle_epi8` (`vpshufb`) 16-entry LUT | `_mm256_dpbusd_epi32` / `_mm512_dpbusd_epi32` (VNNI) or `maddubs_epi16` | `_mm512_popcnt_epi64` / `popcnt64` | `_mm256_cvtph_ps` (F16C) + `_mm256_fmadd_ps` |
| **WASM32 (Browser)** | Compile-time `+simd128` (+ non-SIMD fallback build) | `u8x16_swizzle` (`i8x16.swizzle`) 16-entry LUT FastScan! | `i32x4_dot_i16x8` + `u16x8_extend_low/high_u8x16` | `i8x16_popcnt` | Fast bit-twiddle IEEE-754 f16->f32 + `f32x4_mul/add` |
| **Portable Fallback** | Always compiled (zero `unsafe`) | Scalar 2-nibble LUT accumulation | Exact `i32` multiply-accumulate | `u64::count_ones()` | Portable bit-exact IEEE-754 binary16 decoder |

**Why Rust eliminates `build_multi_isa_x86_shared_lib`:** In C++, compiling one shared library that safely runs across Skylake, Ice Lake, Alder Lake, Zen 3, and Zen 5 without `SIGILL` required `cpu_kernels.py` to compile 8 separate `.o` files with `-fvisibility=hidden` and manual `CPUID`/`xgetbv` assembly. In Rust, `#[target_feature(enable = "avx2,fma,f16c")]` and `#[target_feature(enable = "avx512bw,avx512vnni,avx512vpopcntdq")]` functions live cleanly inside `simd/x86_64.rs` and dispatch via `std::arch::is_x86_feature_detected!` (which automatically verifies `OSXSAVE` + `XCR0` bitmasks!).

### 4.3 `vpack-py`: Single-FFI-Crossing PyO3 / Maturin Bindings

- **ABI:** `abi3-py312` (one wheel works on Python 3.12, 3.13, 3.14+).
- **Zero-copy NumPy interop:** Accepts `PyReadonlyArray1`/`PyReadonlyArray2` (`f32`, `u8`, `u16`, `u32`, `i32`, `u64`) directly without copying input vectors, allocates output NumPy arrays `(out_ids, out_scores)` once, and executes the ENTIRE query pipeline (L2-normalize -> center -> `fwht128x2` -> coarse centroid routing -> Stage-1 FastScan/SDOT + fused delta scan -> Stage-2 FP16/`Packed10`/`Grouped9` rerank with optional adaptive `z*sigma` -> deterministic Top-K) inside **one `py.allow_threads(|| ...)` block**.
- **Target latency:** Total Python -> Rust -> Python FFI crossing `< 3 us` (measured via empty/1-vector round-trip), cutting `B=1` wrapper overhead by `10x–20x` vs chained `ctypes` calls.
- **Persistent mmap handles (`PyVpackIndex`, `PyIvfPq4dIndex`, `PyIvfMaxSimIndex`, `PyBm25Index`, `PyMmapTextStore`):** Owned as Rust `Arc`-backed immutable/epoch-guarded handles (`Send + Sync`), dropping Python heap GC overhead on 1M-doc indexes to near zero.

### 4.4 `vpack-wasm`: Replacing `examples/vpack-webgpu/vpack.js`

Current `packages/fast-search/examples/vpack-webgpu/vpack.js` (340 lines) manually re-implements `hadamardBlocks`, `prepareQuery`, `halfValues`, `Packed10` refinement, `countBits`, and scalar JS scans for `gw1b_fwht` and `pq4d_c16` only.

`vpack-wasm` compiles `vpack-core` with `--no-default-features` (zero `std`, zero `mmap`, zero threads required in single-threaded browser workers) for `wasm32-unknown-unknown` with `-C target-feature=+simd128` (plus a feature-detected scalar fallback for legacy browsers without SIMD128):

1. **Drop-in replacement for `vpack.js` CPU backend:** Exposes `WasmVpackEngine` (`load_vpack_v3(bytes)`, `load_split_assets(index_json, codes, norms, p10_high, p10_low, p10_scales)`, `search_dense(query_f32, top_k, rerank_depth)`, `search_bm25(query_text, top_k)`, `search_hybrid(query_text, query_f32, top_k, rrf_k)`).
2. **SIMD128 `i8x16.swizzle` FastScan:** Evaluates 16 documents per SIMD instruction for `pq4d_c16` and `osq_2b`, yielding `~8x–15x` speedup over scalar JS loops in Chrome/Firefox/Safari while keeping binary size `< 180 KB` gzipped (`opt-level = "s"` / `"z"` + `lto = true` + `wasm-opt -O3`).
3. **Full browser `Packed10` reranking + `BM25` for static web archives:** Enables instant offline hybrid lexical + semantic search directly in the browser tab using the exact same `MaxScoreBulkScorer` and `Packed10` Stage-2 refinement as desktop CPU.
4. **WebGPU interop retained:** `vpack-wasm` exports `prepare_query_for_webgpu(query_f32)` returning the exact rotated `Float32Array` LUT / bit-words so `examples/vpack-webgpu` keeps its `pq4d.wgsl` / `scan.wgsl` WebGPU fast path when `preferGpu()` beats WASM SIMD128, while delegating all query prep, CPU scanning, `Packed10` reranking, and `BM25` to `vpack-wasm`.

### 4.5 `vpack-ffi`: Zero-Python C99 ABI for SereneDB (C++)

Strictly enforces `M-ISOLATE-DLL-STATE` (portable `#[repr(C)]` types only; zero cross-DLL `static`, `TypeId`, `Vec`, or `String` sharing) and zero-unwind panic safety:

```c
/* Generated by cbindgen into packages/fast-search/crates/vpack-ffi/include/vpack.h */
typedef struct VpackIndex VpackIndex;
typedef struct VpackIvfIndex VpackIvfIndex;
typedef struct VpackBm25Index VpackBm25Index;

typedef enum VpackStatus {
    VPACK_OK = 0,
    VPACK_ERR_INVALID_ARG = 1,
    VPACK_ERR_IO = 2,
    VPACK_ERR_FORMAT = 3,
    VPACK_ERR_DIM_MISMATCH = 4,
    VPACK_ERR_PANIC = 255
} VpackStatus;

typedef struct VpackSearchOptions {
    uint32_t top_k;
    uint32_t rerank_top_r;      /* 0 = Stage-1 only */
    uint32_t nprobe;            /* IVF only; 0 = index default */
    uint32_t max_threads;       /* 0 = auto (P-cores / cgroup / OMP_NUM_THREADS) */
    float    rescore_width_z;   /* <= 0.0 = fixed rerank_top_r; > 0.0 = adaptive z*sigma */
    const uint64_t* allow_bitset;
    size_t   allow_bitset_words;
} VpackSearchOptions;

VpackStatus vpack_open_v3(
    const char* path_utf8,
    bool load_rerank,
    VpackIndex** out_index,
    char* err_buf,
    size_t err_buf_len
);
VpackStatus vpack_search_dense_f32(
    const VpackIndex* index,
    const float* queries,       /* [num_queries * dim] contiguous */
    size_t num_queries,
    size_t dim,
    const VpackSearchOptions* opts,
    int32_t* out_ids,           /* [num_queries * top_k] caller-allocated */
    float* out_scores,          /* [num_queries * top_k] caller-allocated */
    char* err_buf,
    size_t err_buf_len
);
void vpack_index_free(VpackIndex* index);
```

- **Caller-owned output & error buffers:** Zero cross-allocator `free()` hazards between C++ (`libstdc++`/`libc++`) and Rust (`vpack-ffi`).
- **SereneDB C++ integration:** Drop-in static link (`libvpack.a`) or dynamic load (`libvpack.dylib`/`.so`) behind a thin C++ RAII wrapper (`std::unique_ptr<VpackIndex, decltype(&vpack_index_free)>`), enabling SereneDB to query `.vpack v3`, `osq_2b`/`osq_4b`, and `ivf_mmap_v1` shards natively with zero Python overhead.

### 4.6 `vpack-server`: Thin Low-RAM Archive Daemon

- Optional binary crate (`packages/fast-search/crates/vpack-server`) using `axum` + `tokio` + `mimalloc` (`M-MIMALLOC-APPS`) + structured `tracing` events (`M-LOG-STRUCTURED`, zero raw PII/path leaks).
- Loads read-only `mmap` shards (`IVFPQ4D` + `BM25` + `MmapTextStore`) for 1.49M-record public archives and executes CPU search on a dedicated bounded `rayon` pool via `tokio::task::spawn_blocking` (keeping async I/O workers non-blocking per `M-YIELD-POINTS`).
- Endpoints: `GET /healthz`, `POST /v1/search/dense`, `POST /v1/search/bm25`, `POST /v1/search/hybrid` (RRF / TMM-CC fusion + top-`k` late text hydration from `MmapTextStore`).
- Memory target: **`< 20 MB` process RSS overhead** above OS page-cache-backed `mmap` pages, fitting 8/16/24/36/48 GB buckets cleanly with `swap_delta_mib <= 0`.

---

## 5. Static Verification, Safety & Lint Discipline (`ms-rust`)

`packages/fast-search/Cargo.toml` configures workspace-wide lints directly from Microsoft Pragmatic Rust Guidelines (`M-STATIC-VERIFICATION`, `M-LINT-OVERRIDE-EXPECT`, `M-CANONICAL-DOCS`):

```toml
[workspace.lints.rust]
ambiguous_negative_literals = "warn"
missing_debug_implementations = "warn"
redundant_imports = "warn"
redundant_lifetimes = "warn"
trivial_numeric_casts = "warn"
unsafe_op_in_unsafe_fn = "warn"
unused_lifetimes = "warn"

[workspace.lints.clippy]
cargo = { level = "warn", priority = -1 }
complexity = { level = "warn", priority = -1 }
correctness = { level = "warn", priority = -1 }
pedantic = { level = "warn", priority = -1 }
perf = { level = "warn", priority = -1 }
style = { level = "warn", priority = -1 }
suspicious = { level = "warn", priority = -1 }
allow_attributes_without_reason = "warn"
as_pointer_underscore = "warn"
assertions_on_result_states = "warn"
clone_on_ref_ptr = "warn"
empty_drop = "warn"
fn_to_numeric_cast_any = "warn"
map_err_ignore = "warn"
undocumented_unsafe_blocks = "warn"
unnecessary_safety_comment = "warn"
unnecessary_safety_doc = "warn"
unused_result_ok = "warn"
```

Mandatory CI check-in gates for `packages/fast-search/`:
1. `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings`.
2. `cargo test --workspace` (unit, golden binary round-trip against Python fixtures, edge-case `NaN`/zero-norm/tie/bitset tests).
3. `cargo miri test -p vpack-core --no-default-features` (verifies zero UB across `format/view.rs`, `fwht.rs`, `topk.rs`, and `simd/scalar.rs`).
4. `cargo hack --feature-powerset --no-dev-deps check -p vpack-core` (verifies additive feature hygiene `M-FEATURES-ADDITIVE`).
5. `cargo check -p vpack-wasm --target wasm32-unknown-unknown` (verifies `no_std` WASM build never regresses).
6. `cbindgen` drift check (`diff -u crates/vpack-ffi/include/vpack.h <(cbindgen ...)`).
7. `cargo audit` and `make leak-check` (zero personal paths/hostnames).

---

## 6. Phased Migration Waves (`R0` -> `R3`) with Parity Gates & Rollback

Every wave runs **paired ABBA benchmarks** via `.venv/bin/fast-worker run --profile bench` across **`B = 1, 2, 4, 8, 16, 64`** on both **M4 Pro (Apple9)** and **M5 (Apple10)**, checking full-job peak RSS against **8, 16, 24, 36, and 48 GB** 78–80% decimal buckets (`swap_delta_mib <= 0`).

### Wave R0 — Workspace Foundation, Container Parity, `osq_2b`/`osq_4b` + `pq4d_c16`, and `vpack-py` Spike

- **Scope:**
  - Scaffold the Rust workspace under `packages/fast-search/` (`Cargo.toml`, `rust-toolchain.toml`, `crates/vpack-core`, `crates/vpack-py`) while keeping `packages/fast-search` in root `pyproject.toml` `[tool.uv.workspace]`.
  - Implement validated zero-copy `.vpack v3` (`RFVP0001`) + `ivf_mmap_v1` (`FSIVFPQ1`/`FSIVFMS1`) readers/writers, bit-exact NumPy-compatible `fwht128x2`, `MinTopK`, `allow_bitset`.
  - Implement `osq_2b` (4-query-tiled `vqtbl1q_u8` FastScan + FP32 polish), `osq_4b` (`vdotq_s32` SDOT), `pq4d_c16` FastScan, and FP16/`Packed10`/`Grouped9` Stage-2 rerankers across NEON, AVX2/AVX-512, and scalar.
  - Expose opt-in `vpack-py` (`cpu_backend="rust"` in Python callers).
- **Acceptance & Parity Gates:**
  - **Format parity:** 100% round-trip compatibility on every existing `.vpack v3` and `ivf_mmap_v1` test fixture in `packages/fast-shared/tests/`.
  - **Numerical parity:** `max_abs_diff <= 1e-4` vs NumPy/C++17 oracle across `D in {128, 384, 512, 768, 1024, 1536}`, exact `(-score, id)` ties, zero-norm sentinels, `NaN`/`Inf` propagation, zero `allow_bitset` leaks.
  - **Performance gate (paired ABBA, 100K & 1M Cohere MS MARCO, `B=1, 2, 4, 8, 16, 64`):**
    - `vpack-rs` throughput `>= 0.98x` C++17 NEON on every batch size (`B=1..64`) on M4 Pro & M5.
    - `B=1` single-FFI-crossing wrapper latency `< 5 us` (measured vs `~30–63 us` Python wrapper path).
    - `osq_2b` holds `>= 3.0x` vs `e8_2b` CPU and `osq_4b` holds `>= 95.0%` `R=0` recall (`fs-m6ie` kill gates).
- **Rollback:** `vpack-py` is purely opt-in (`cpu_backend="rust"`). Default `cpu_backend="auto"` stays on existing C++17 kernels; set `FAST_SILICON_DISABLE_RUST=1` or uninstall wheel to revert instantly.

### Wave R1 — Full Retrieval Engine Parity (IVF+SOAR+Delta, WARP MaxSim, BM25 MaxScore, `MmapTextStore`, Adaptive `z*sigma`, Remaining Codecs)

- **Scope:**
  - Port remaining `.vpack v3` codecs (`gw1b_fwht`, `e8_2b`, `l5_r4`, `e8q_c4`) into `vpack-core`.
  - Implement `IVFPQ4DIndex` with `mu_c` residual PQ4D + SOAR spilling (`fs-uifq`), cardinality-aware filtered IVF planner + per-list `popcnt` + direct FP16 crossover (`fs-0ryj`), and **fused zero-tax segmented append-only micro-delta + SPFresh/LIRE split-merge** (`fs-1wz7`).
  - Implement `WARP_SELECT` dynamic missing-token imputation for `IVFMaxSimIndex` (`fs-j673`).
  - Implement Windowed L1-TAAT `BM25 MaxScoreBulkScorer` (`W=1024`, stopword/filtered/multi-window unblocked, `fs-p12t`), `MmapTextStore` (`fs-xa2r`), and error-calibrated adaptive `z*sigma` re-scoring + `F_NOCACHE` batched `pread` (`fs-gwr8`).
- **Acceptance & Parity Gates:**
  - Every subsystem matches or beats its C++17 Stage-0 receipt (`>= 0.98x` paired ABBA across `B=1..64`, `0` recall loss vs C++17 oracle).
  - **`fs-1wz7` unlock gate:** Fused Rust live micro-delta achieves `>= 10x` faster 250-row appends on 100K/1M IVF indexes (`< 1 ms`) with steady-state live search latency `<= 1.03x` (defeating the `+63 us` Python-wrapped tax!).
  - **`fs-p12t` gate:** 100% exact top-`k` IDs vs brute-force float32 BM25 on FiQA 50K (`6,648/6,648` queries), `>= 1.9x` vs legacy BMW.
  - **`fs-xa2r` gate:** `>= 90%` text RSS reduction on 200K+ corpus, `< 50 us` top-20 lookup.
- **Rollback:** Per-subsystem Python dispatch guard (`FAST_SILICON_RUST_SUBSYSTEMS=...` / `FAST_SILICON_DISABLE_RUST=1`); existing `cpu_kernels.py` remains untouched as fallback until Wave R3.

### Wave R2 — Browser `vpack-wasm`, SereneDB `vpack-ffi` C ABI, and `vpack-server` Daemon

- **Scope:**
  - Build `vpack-wasm` (`wasm32-unknown-unknown` + `simd128` + scalar fallback) and swap `packages/fast-search/examples/vpack-webgpu/vpack.js` CPU scan + query prep + `Packed10` rerank + `BM25` onto `vpack-wasm` while preserving `pq4d.wgsl`/`scan.wgsl` WebGPU acceleration.
  - Build `vpack-ffi` (`libvpack.{a,dylib,so}` + `include/vpack.h`), plus a C++17 integration harness verifying zero-Python SereneDB-style open/search/filter/close under ASan/UBSan (`-fsanitize=address,undefined`).
  - Build `vpack-server` binary targeting 1.49M-record archives (`MmapTextStore` + hybrid `IVFPQ4D` + `BM25`).
- **Acceptance & Parity Gates:**
  - **Browser parity:** `examples/vpack-webgpu/benchmark.mjs` passes exact score parity (`<= 2e-5`) between `vpack-wasm`, WebGPU, and Python `.vpack v3`, with `>= 4x` CPU speedup over scalar JS `vpack.js` and gzipped `.wasm` size `< 200 KB`.
  - **FFI safety:** Zero ASan/UBSan/LSan leaks across 10,000 C++ open/search/error/free cycles; panic injection returns `VPACK_ERR_PANIC` without unwinding into C++.
  - **Daemon footprint:** `vpack-server` on 1.49M records holds `< 20 MB` non-mmap heap RSS (`swap_delta_mib <= 0`) and matches Python hybrid top-10 IDs 100%.
- **Rollback:** Keep legacy `vpack.js` archived or gated behind `?legacy_js=1` for one release cycle; `vpack-ffi` and `vpack-server` are purely additive artifacts.

### Wave R3 — Default Cutover & `cpu_kernels.py` Shrink

- **Scope:**
  - Configure CI wheel builds (`maturin` for `macos-arm64`, `manylinux_x86_64`, `manylinux_aarch64`) and make `vpack-py` the default CPU backend in `fast-shared` (`cpu_backend="auto"` prefers `vpack_rs`, falling back cleanly to pure-NumPy when wheel is unavailable).
  - Retire duplicated C++17 retrieval and BM25 source strings from `cpu_kernels.py`, shrinking `cpu_kernels.py` from `26,362` lines to `< 2,500` lines (ISA detection, thin dispatch wrappers, and pure-NumPy references).
- **Acceptance & Parity Gates:**
  - Full `make test-cpu-pausable`, `make test-hw`, `make guard`, `make spill-guard`, `make leak-check`, and standard `benchmark_outcomes.py` / `benchmark_hardest.py` / `benchmark_monorepo.py` show zero regressions across M4 Pro and M5.
- **Rollback:** Perform cutover and C++ deletion in **two separate PRs** separated by a full release tag; reverting PR 1 restores C++17 default immediately without re-adding deleted code.

---

## 7. Recommended `tk` Ticket Specs for the `vpack-rs` Epic

Below are ready-to-create tickets structured for `tk` (matching repo conventions, user-visible outcomes, and pure-CPU + paired ABBA gates):

### Epic: `[arch][vpack-rs] Shared Rust Retrieval Core (PyO3, WASM SIMD128, C ABI & Standalone Daemon)`
- **Type:** `epic` | **Priority:** `1` | **Tags:** `vpack, rust, fast-shared, cpu, wasm, ffi`
- **User Outcome:** Replaces 26K+ lines of runtime-compiled C++17 strings and slow scalar browser JS with one prebuilt, memory-safe Rust core that eliminates Python query wrapper overhead, accelerates browser search, enables zero-Python SereneDB embedding, and runs 1.49M-record archive search with `< 20 MB` daemon overhead.

### Child Tickets

1. **`[vpack-rs][R0-a] Workspace Scaffold, Zero-Copy .vpack v3 / ivf_mmap_v1 Parser & Bit-Exact FWHT`**
   - **Deps:** Epic | **Tags:** `vpack-rs, rust, format, cpu`
   - **Scope:** Scaffold the Rust workspace under `packages/fast-search/` (`Cargo.toml`, `rust-toolchain.toml`, `crates/vpack-core`) while keeping `packages/fast-search` in root `pyproject.toml` `[tool.uv.workspace]`, implement `bytemuck`-validated zero-copy `.vpack v3` (`RFVP0001`) + `ivf_mmap_v1` (`FSIVFPQ1`/`FSIVFMS1`) readers/writers, bit-exact NumPy PCG64 `fwht128x2` signs, `MinTopK`, and `allow_bitset`.
   - **Acceptance Criteria:** 100% golden byte-for-byte round-trip parity with Python test fixtures; `cargo miri test -p vpack-core --no-default-features` clean; `cargo clippy -- -D warnings` clean; `cargo hack --feature-powerset check` clean; `make leak-check` clean.

2. **`[vpack-rs][R0-b] Core SIMD Codecs (OSQ-2b/4b, PQ4D-C16, FP16/Packed10/Grouped9) & Opt-In vpack-py Wheel`**
   - **Deps:** `R0-a` | **Tags:** `vpack-rs, rust, simd, pyo3, cpu`
   - **Scope:** Implement `aarch64` NEON (`vqtbl1q_u8`, `vdotq_s32`), `x86_64` runtime-dispatched AVX2/AVX-512, and scalar HAL for `osq_2b`, `osq_4b`, `pq4d_c16`, and FP16/`Packed10`/`Grouped9`; ship opt-in `vpack-py` (`abi3-py312`, single FFI crossing, GIL released under `rayon`).
   - **Acceptance Criteria:** `max_abs_diff <= 1e-4` vs NumPy/C++17 across `D in {128, 384, 1024, 1536}` including zero-norm, `NaN`, ties, and `allow_bitset`; paired ABBA (`fast-worker --profile bench`, M4 Pro & M5, `B=1,2,4,8,16,64`) `>= 0.98x` C++17 NEON; `B=1` wrapper overhead `< 5 us`; fits 8–48 GB decimal buckets with `swap_delta_mib <= 0`.

3. **`[vpack-rs][R1-a] Native IVF-PQ4D+SOAR+mu_c, Filtered Planner & Zero-Tax Fused Delta Buffer (Unblocks fs-1wz7)`**
   - **Deps:** `R0-b` | **Tags:** `vpack-rs, rust, ivf, cpu`
   - **Scope:** Port `IVFPQ4DIndex` with `mu_c` + SOAR (`fs-uifq`), cardinality-aware filtered planner + per-list `popcnt` + FP16 crossover (`fs-0ryj`), optional macOS `Accelerate` `cblas_sgemm`, and fused in-Rust segmented append-only micro-delta + SPFresh/LIRE split-merge (`fs-1wz7`).
   - **Acceptance Criteria:** 100/100 appended IDs immediately visible; 250-row append `< 1 ms` (`>= 10x` faster on 1M index); steady-state live delta search latency `<= 1.03x` (beating the killed `+63 us` Python delta); paired ABBA `>= 0.98x` C++17 IVF across unfiltered & 0.1%–50% filtered suites on M4 Pro & M5.

4. **`[vpack-rs][R1-b] WARP MaxSim, BM25 MaxScoreBulkScorer, MmapTextStore, Adaptive z*sigma & Remaining Codecs`**
   - **Deps:** `R0-b` | **Tags:** `vpack-rs, rust, bm25, maxsim, cpu`
   - **Scope:** Implement `WARP_SELECT` (`fs-j673`), Windowed L1-TAAT `MaxScoreBulkScorer` (`fs-p12t`), `MmapTextStore` (`fs-xa2r`), calibrated adaptive `z*sigma` + `F_NOCACHE` batched `pread` (`fs-gwr8`), and `gw1b_fwht` / `e8_2b` / `l5_r4` / `e8q_c4` parity.
   - **Acceptance Criteria:** 100% exact top-`k` BM25 parity on FiQA 50K (`>= 1.9x` vs legacy BMW); `MmapTextStore` `< 50 us` top-20 lookup & `>= 90%` RSS drop; `MockIo` tests verify `F_NOCACHE`/short-read/`EIO` handling; paired ABBA `>= 0.98x` C++17 receipts across `B=1..64`.

5. **`[vpack-rs][R2] Browser vpack-wasm (SIMD128 Replacing vpack.js), SereneDB vpack-ffi C ABI & vpack-server Daemon`**
   - **Deps:** `R1-a`, `R1-b` | **Tags:** `vpack-rs, wasm, ffi, server, archive`
   - **Scope:** Ship `vpack-wasm` (`i8x16.swizzle` FastScan + `Packed10` + `BM25`) replacing `examples/vpack-webgpu/vpack.js` CPU path; ship `vpack-ffi` (`libvpack` + `vpack.h` + ASan/UBSan C++ smoke test); ship `vpack-server` (`axum` + `mimalloc`) serving 1.49M-record archives.
   - **Acceptance Criteria:** Browser `benchmark.mjs` parity `<= 2e-5` and `>= 4x` speedup vs scalar JS (`< 200 KB` gzipped `.wasm`); zero ASan/UBSan leaks and verified `VPACK_ERR_PANIC` catch across C FFI; `vpack-server` `< 20 MB` non-mmap RSS overhead and 100% hybrid top-10 ID parity with Python.

6. **`[vpack-rs][R3] Default vpack-py Cutover, Multi-Platform Wheel CI & cpu_kernels.py Retirement`**
   - **Deps:** `R2` | **Tags:** `vpack-rs, ci, cleanup, fast-shared`
   - **Scope:** Enable `maturin` wheels (`macos-arm64`, `linux-x86_64`, `linux-aarch64`), switch `fast-shared` default CPU backend to `vpack_rs` (PR 1), verify full benchmark + hardware suites, then remove retired C++17 strings from `cpu_kernels.py` shrinking it to `< 2,500` lines (PR 2).
   - **Acceptance Criteria:** Full `make test-cpu-pausable`, `make test-hw`, `make guard`, `make spill-guard`, `make leak-check`, and `benchmark_outcomes.py` / `benchmark_hardest.py` / `benchmark_monorepo.py` pass with zero regressions on M4 Pro and M5.
