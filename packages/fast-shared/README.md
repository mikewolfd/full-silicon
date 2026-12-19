# fast-shared

Shared Apple Silicon runtime, hardware dispatch policy, compact vector indexing, KV compression, Parquet ETL pipelines, HTTP serving, and memory measurement used across [`Full Silicon`](https://github.com/mikewolfd/full-silicon).

Runs 100% locally with zero telemetry and zero runtime dependency on `torch` or `transformers`. See [full cross-silicon benchmarks](../../docs/BENCHMARKS.md).

## Requirements

- Apple Silicon Mac (`M1-M5`), macOS 15+ for Core ML ANE and native modules (`macOS 14+` for GPU-only MLX), Python 3.12+, and `uv`. Metal GPU and Core ML ANE modules require Apple Silicon macOS, while CPU retrieval and BM25 (`fast_shared.cpu_kernels`, `CompactRetrievalIndex`, `BM25Index`, `HybridRetrievalPipeline`) run cross-platform on macOS and Linux (`x86_64` AVX-512/AVX2 and ARM64 NEON/portable C++17) via `cpu_backend` (`auto`, `avx512`, `avx2`, `neon`, `neon_i8mm`, `portable_cpp`, `numpy`) or `FAST_SILICON_CPU_BACKEND`.

## Quickstart

```bash
git clone https://github.com/mikewolfd/full-silicon
cd full-silicon
uv sync --python 3.13 --package fast-shared --inexact

.venv/bin/full-silicon-hw-check          # Probe chip, RAM ceiling, and OS / Core AI support (alias: fast-silicon-hw-check)
.venv/bin/fast-bench-check --check-ps    # Check for background GPU/CPU contenders before benchmarking
.venv/bin/fast-ir-guard --strict-bool-mask --coreml packages/fast-shared/src packages/fast-shared/tests
```

```python
import os
from fast_shared import BM25Index, CompactRetrievalIndex, detect_cpu_isa
from fast_shared.bench import check_system_quiescence, read_process_rusage_v6
from fast_shared.runtime_lessons import DynamicSiliconPolicy

warnings = check_system_quiescence()
policy = DynamicSiliconPolicy()  # Probes Apple9 (M4) vs Apple10+ NAX (M5), RAM ceiling, and OS version
plan = policy.resolve(workload="extraction", batch_size=8, seq_len=512)
isa = detect_cpu_isa()           # Cross-platform backend selection: neon / avx512 / avx2 / portable_cpp / numpy
mem = read_process_rusage_v6(os.getpid())  # Physical + Neural Engine footprint
```

### Four-thread CPU vector search

`index.search_dense(query, k=10, rerank_top_r=64, use_metal=False, max_threads=4)`
uses up to four native threads for the compressed scan and FP16 reranking.
The default `cpu_backend="auto"` selects a supported kernel on the host.
NumPy and BLAS thread limits are configured separately.
Pass `use_rerank=False` to search just the compressed codes in an index that also stores FP16 vectors.

### Batch resource lookup in RefSpec

Open a pack once and reuse the handle for each group of query embeddings.
Pass a matrix with one row per query. The result has one ranked list of
`(resource_id, score)` pairs per row, including an empty list for a zero
or nonfinite query. Use `search_rids` for a single query.

```python
from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex

with CompactRetrievalSemanticIndex.from_vpack(
    path, trusted_sidecar_digest=digest, rerank_top_r=128, use_metal=False
) as index:
    for queries in query_groups:
        hits = index.search_rids_batch(queries, top_k=10, min_cosine=-1.0)
        consume(hits)
```

For unfiltered searches, refined dense `pq4d_c16` indexes process up to
16 queries per scan on CPU or Metal. The last group runs immediately.
Other searches retain the single-query path. Both methods accept
`allowed_rids` as a collection of resource IDs or a byte mask indexed by
resource ID, with one byte per ID (0 or 1). A batch shares one filter.
A per-call `rerank_top_r` overrides the handle's refinement depth.

Both methods default to 40 hits and a minimum cosine of 0.55. Packs
carry no calibrated floor, so `recommended_min_cosine` returns `None`.
Use a minimum of −1.0 for nearest-neighbor comparisons. For
relevance filtering, validate the cutoff on labeled queries for the
embedding model and corpus. [Batch and cutoff measurements](../../scratch/vpack_rid_batch/report.md)

### Sequential resource IDs in v3 files

When each document's resource ID equals its zero-based position, pass
`rid_layout="identity"` to `write_vpack_v3` or `write_vpack` and omit
`rids_per_doc`. The reader shares memory-mapped offsets with the resource ID
lookups. This saves eight bytes per document in dense indexes and in
multi-vector indexes where every document has a vector. When some documents
have no vectors, the file keeps the reverse lookup and saves four bytes per
document. Header size and alignment also affect the file size.

Use the updated reader for these files. The default `rid_layout="explicit"`
supports older readers, custom IDs and multiple resources per document.

### Smaller PQ4D refinement stores

For a dense `pq4d_c16` index, pass `rerank_precision="packed10"` to
`CompressedVPackIndex.build` or `write_vpack_v3` to store each document with
10 bits per coordinate and one FP16 scale. At 1,024 dimensions the refinement
takes 1,282 bytes per passage, versus 2,048 bytes for FP16. `open_vpack_v3`
recognizes either inline storage or a content-addressed sibling selected with
`rerank_sidecar=True`. Deploy the updated reader with the index. Preserve the
sibling when copying an external index and pass the writer's digest as
`trusted_sidecar_digest` to bind the file to its contents.

For a smaller PQ4D refinement payload, select `rerank_precision="grouped9"`.
It stores nine bits per coordinate and one FP16 scale for each group of sixteen
coordinates. At 1,024 dimensions this takes 1,280 bytes per vector (37.5% below
FP16). The v3 writer supports inline and digest-bound external `.g9` storage.

Use the ordinary `search_dense` call, including `allow_ids` or `allow_mask`,
on CPU or Metal. CPU refinement uses the same thread limit as the PQ4D scan.
Small shortlists run on one thread to avoid dispatch overhead. Choose `rerank_top_r` using held-out queries from your workload.
The existing FP16 option remains the default.

For multi-vector PQ4D, pass the document token boundaries as `doc_offsets` and
select `grouped9` when writing. Search the reopened index with `search_maxsim`.
Metal decodes shortlisted document rows inside the scoring kernel. CPU shares
decoded rows across queries in each batch. The native CPU scorer honors the worker’s
automatic thread limit through `OMP_NUM_THREADS`. Linux ARM64 uses NEON when the
kernel advertises half-precision vector arithmetic. Rerank depth affects recall for
each precision. [LegalBench size, latency and recall measurements](../../scratch/vpack_refinement/README.md#public-grouped9-maxsim)

```python
from fast_shared.vpack_compressed import open_vpack_v3, write_vpack_v3

write_vpack_v3("passages.vpack", token_embeddings, doc_offsets=offsets,
               codec="pq4d_c16", rerank_precision="grouped9", rerank_sidecar=True)
with open_vpack_v3("passages.vpack") as index:
    ids, scores = index.search_maxsim(query_tokens, k=10, rerank_top_r=69, use_metal=True)
```

### Single-query Metal search on a uniform L5 index

Pass `l5_split_r512=True` to `search_dense` to scan the sign bits first, then score 512 passages with full L5. The option works with existing uniform (`l5_compand_mode="none"`) indexes, including memory-mapped files. The first eligible search caches an additional `dim / 8 + 2` GPU bytes per passage for signs and norms. `rerank_top_r` controls how many of the 512 passages receive optional FP16 refinement. Measure recall on your own queries when choosing this depth.

```python
from fast_shared.vpack_compressed import open_vpack_v3

with open_vpack_v3(index_path) as index:
    ids, scores = index.search_dense(
        query_embedding, k=10, rerank_top_r=32, use_metal=True, l5_split_r512=True
    )
```

On a single index of one million MS MARCO passages, split-plane search recovered 9,951 of 10,000 exact neighbors on both Macs. Median single-query latency fell from 4.10 to 2.44 ms on M4 Pro and from 4.43 to 2.59 ms on M5. The median paired speedup over full L5 was 1.71× on both machines with four threads and headroom. [Public single-query results](../../docs/benchmarks/vpack_public_l5_split_r512_1m_headroom.json)

### Batched dense search with E8Q C4

Choose `codec="e8q_c4"` when building a dense index to store each block of eight coordinates in four bits. The optional FP16 vectors let search refine the top candidates. The codec supports single queries and batches on Metal, plus a NumPy CPU path. Tune `rerank_top_r` against held-out queries from your corpus.

```python
from fast_shared.vpack_compressed import open_vpack_v3, write_vpack_v3

write_vpack_v3("passages.vpack", passage_embeddings, codec="e8q_c4")
with open_vpack_v3("passages.vpack") as index:
    ids, scores = index.search_dense(
        query_batch, k=10, rerank_top_r=281, use_metal=True
    )
```

The public Metal search returned identical top-10 hit counts for C4 and `pq4d_c16` on 512 queries, using four CPU threads and worker headroom. The table shows median paired throughput ratios for **batches of 16**. Each arm used adjacent rerank depths calibrated on these evaluation batches. The example depth of 281 comes from the 250K M5 fixture. [Paired throughput, exact depths and per-round results](../../docs/benchmarks/vpack_public_e8q_c4_matched_b16_headroom.json)

| Corpus | Mac | C4 / PQ at 99.00% recall | C4 / PQ at 99.51% recall |
| --- | --- | ---: | ---: |
| 20K FiQA, 512D | M4 Pro | 1.29× | 1.13× |
| 20K FiQA, 512D | M5 | 1.22× | 1.06× |
| 250K MS MARCO, 1024D | M4 Pro | 1.61× | 1.55× |
| 250K MS MARCO, 1024D | M5 | 1.62× | 1.54× |

With one record ID per passage and inline FP16 refinement, the 20K × 512D v3 file measured 21.44 MB for C4 and 22.08 MB for PQ4D. At 250K × 1024D, the files measured 532.01 MB and 548.01 MB. File sizes include the packed codes, lookup data, mappings and header.

### Faster E8 index builds on Metal

Set `e8_fused_encode=True` when building or appending an `e8_2b` index. The option combines the four candidate code searches in a Metal kernel and uses the reference rounding for close choices. Both Macs produced identical packed codes, FP16 metadata, centering vectors, FP16 rerank vectors, and reopened search results relative to their respective stock builds. CPU, small inputs, custom alpha grids and other supported dimensions use the stock encoder.

```python
from fast_shared.vpack_compressed import write_vpack_v3

write_vpack_v3(
    "passages.vpack", passage_embeddings, codec="e8_2b",
    e8_fused_encode=True, use_metal=True,
)
```

The totals include normalization, rotation, encoding, writing a v3 file with inline FP16 refinement, and reopening it. Each corpus used warm filesystem cache, four threads, and worker headroom. Median paired speedups are calculated per round. [Public build, byte parity and compiler measurements](../../docs/benchmarks/vpack_e8_fused_public_build_headroom.json)

| FiQA embeddings | M4 Pro stock → fused | M4 Pro speedup | M5 stock → fused | M5 speedup |
| --- | ---: | ---: | ---: | ---: |
| BGE, 20K × 384D | 180 → 53 ms | 3.53× | 314 → 83 ms | 3.79× |
| EmbeddingGemma, 50K × 512D | 603 → 175 ms | 3.40× | 999 → 237 ms | 4.34× |
| FastPplx, 50K × 1024D | 1,201 → 291 ms | 4.12× | 1,968 → 373 ms | 5.36× |

## Core capabilities

| Capability | Module | What it provides |
| --- | --- | --- |
| **Dynamic silicon dispatch** | `fast_shared.runtime_lessons` | Routes workloads by chip (`Apple9` vs `Apple10+ NAX`), unified memory budget (`<= 80%` wired ceiling; auto batch/pack sizing), and batch size, alongside first-fit-decreasing sequence packing. |
| **Compact & hybrid retrieval (`MaxSim` + ANE/`GenRM` rerank)** | `fast_shared.cpu_kernels`, `retrieval_index`, `hybrid_retrieval` | `CompactRetrievalIndex` and `BM25Index` run multi-core C++17 SIMD kernels across Apple Silicon & non-Apple CPUs (`neon`, `avx512` VNNI+VPOPCNTDQ, `avx2`, `portable_cpp`, plus opt-in `neon_i8mm` and `numpy` fallback) via `cpu_backend`: `100K x 1024d` search in **0.30 ms/q** (`binary_int8`) / **0.75 ms/q** (`int8`), **16.43x** batched `Q=16` speedup, **14.86x** skewed `MaxSim` speedup, and **10.79x-13.16x** gated Block-Max WAND BM25 (`6.05x` stacked hybrid E2E), alongside contextual 256-char `MaxSim` (`0.7569` `LegalBench-RAG`), `GenRMRerankFusion` (`0.7803`), `rrf_fuse`, and `HybridRetrievalPipeline`. |
| **Quantized KV & mixed-bit fusion** | `fast_shared.kv_quant` | `QuantizedKVCache` runs attention over packed 8-bit (`q8`) and rotated 4-bit (`q4_quarot`, 3.56x smaller KV, 2.13x faster decode than 8-bit KV at 16K) caches, plus `SpecBucketedLinearGroup`. |
| **Shared vision & OCR primitives** | `fast_shared.qwen35_vision`, `gemma4_vision`, `vision_preprocess` | Ported Qwen3.5 & Gemma-4 vision towers, 3D MRoPE helpers, ink cropping, lazy MLX imports, and public OCR evaluators (`outcome_eval.ocr`). |
| **Hybrid `PrefixTree`, GPU argmax & PLD** | `fast_shared.prefix_tree`, `argmax`, `pld_drafter` | 256-token SHA-256 prefix cache for KV and block-32 INT8 GatedDeltaNet states (3.76x smaller), single-pass NaN/Inf-safe Metal `gpu_argmax_conf`/`gpu_argmax_nan` (2x less vocab DRAM traffic), and grammar-checked prompt-lookup drafting. |
| **Schema grammars & resumable ETL** | `fast_shared.grammar`, `pipeline_llm`, `parquet_pipeline` | Per-document `llguidance` JSON Schema enforcement, 4-gram loop detection, deferred retries on truncated outputs, header-anchored Parquet chunking (+33-46% legal retrieval lift), and resumable shards. |
| **GPU top-k sampling & self-consistency** | `fast_shared.grammar`, `self_consistency` | `gather_topk_stats_mlx` + `try_sample_topk_row` (`2.49x` on `Qwen3.5-4B` `MATH-500`, `1.59x` on `FastGemma4` sampled decode), CPU `argpartition` top-256 fast path, and engine-agnostic `generate_self_consistent` majority voting (`select_majority_answer`, `select_majority_json`, `extract_choice_letter`, auto-enabling `rolling=True` at `>= 4` samples, `adaptive=False` default). |
| **Core ML / Core AI & Metal 4 MPP** | `fast_shared.coreai_pipeline`, `parallel_coreml`, `ir_dtype_guard`, `mpp_linear` | Parallel Core ML bucket compilation (2.0-2.1x faster), FP16 `.aimodel` ANE lowering on macOS 27.2.1, static AST/MIL dtype lints (`fast-ir-guard`), and inline-XOR Apple10 NAX linear wrappers. |
| **4-bucket memory & outcome harness** | `fast_shared.bench`, `outcome_eval` | Tracks Metal allocator memory, process `phys_footprint`, `neural_footprint`, mapped model pages, and ANE daemon deltas (`aned`), paired with deterministic evaluators and interleaved regression gates. |

## Provided modules

| Module | Key exports / CLI |
| --- | --- |
| `fast_shared.runtime_lessons` | `DynamicSiliconPolicy`, `resolve_dynamic_execution_plan`, `recommend_silicon_budget`, `pack_sequences_ffd` |
| `fast_shared.cpu_kernels` / `retrieval_index` / `hybrid_retrieval` | `detect_cpu_isa`, `resolve_cpu_backend`, `CompactRetrievalIndex`, `BM25Index`, `HybridRetrievalPipeline`, `score_document_windows` |
| `fast_shared.qwen35_vision` / `gemma4_vision` / `vision_preprocess` | `FastQwen35VisionModel`, `FastGemma4VisionModel`, `crop_to_ink`, `preprocess_gemma4_image`, `prepare_pplx_image_item` |
| `fast_shared.kv_quant` | `QuantizedKVCache`, `HadamardTransformBank`, `SpecBucketedLinearGroup`, `fused_quantized_sdpa` |
| `fast_shared.prefix_tree` / `pld_drafter` | `PrefixTree`, `admit_prefix`, `quantize_gdn_state_block32`, `PromptLookupDrafter`, `filter_drafts_with_grammar` |
| `fast_shared.embeddings` | `MappedEmbedding`, `truncate_and_normalize`, `tile_aligned_slices`, `set_mlx_cache_limit` |
| `fast_shared.parquet_pipeline` | `embed_parquet`, `CorpusBackfillConfig`, `plan_header_anchored_windows` |
| `fast_shared.grammar` / `pipeline_llm` / `extractconf` | `GrammarHelper`, `gather_topk_stats_mlx`, `try_sample_topk_row`, `detect_catastrophic_token_loop`, `extract_parquet`, `run_deferred_retries`, `normalize_extraction_telemetry`, `ExtractConfCalibrator` |
| `fast_shared.croq` | `calibrate_split_crc`, `calibrate_scrc_pac`, `calibrate_scrc_pac_dkw`, `calibrate_scrc_i_dkw`, `build_fit_candidate_thresholds`, `SelectiveRiskCalibration`, `clopper_pearson_ucb`, `hoeffding_kl_ucb` |
| `fast_shared.self_consistency` | `generate_self_consistent`, `select_majority_answer`, `select_majority_json`, `extract_choice_letter`, `canonical_json_key` |
| `fast_shared.server` | `ManagedHTTPServer`, `UnifiedOpenAIServer`, `ChatMicroBatcher` (forwards `reasoning`, `thinking_budget_tokens`, `answer_max_tokens`) |
| `fast_shared.coreai_pipeline` / `parallel_coreml` | `build_coreai_opt_config`, `compile_buckets_parallel`, `inspect_coreml_bundle_placement` |
| `fast_shared.bench` / `outcome_eval` | `fast-bench-check`, `FourBucketMemoryProbe`, `read_process_rusage_v6`, `evaluate_promotion_gates`, `evaluate_legalbench_rankings` |
| `fast_shared.hw_check` / `ir_dtype_guard` / `roofline` | `full-silicon-hw-check`, `full-silicon-probe`, `full-silicon-audit` *(legacy: `fast-silicon-*`)*, `supports_apple10_nax`, `detect_apple10_d256_force_fused`, `fast-ir-guard` |
| `fast_shared.argmax` | `gpu_argmax_conf`, `gpu_argmax_nan`, `stats_to_logprob_margin` |
| `fast_shared.metal_mpp` / `metal_mpp_int8` / `mpp_linear` / `ane_ffn` | `HEADER_MPP`, `mpp_linear_bf16`, `mpp_quantized_linear`, `MppQuantizedLinear`, `AneWave`, C++/ObjC++ headers |

## Shared Parquet controls

The shared CLI and `embed_parquet` separate source reading (`--batch-rows`), encoder calls (`--encode-batch-rows`), and shard writes (`--shard-rows`):

| Option | Controls | Default |
| --- | --- | --- |
| `--batch-rows` | Source rows read and prepared together (`32` for whole PDFs; `4096` for short rows) | `4096` |
| `--encode-batch-rows` | Maximum chunks sent per `encode_corpus` call | `4096` |
| `--shard-rows` | Output rows per stored shard (with `--resume`) | `65536` |
| `--max-chunk-tokens` | Final chunk limit including prefix and special tokens | `512` |
| `--overlap` | Repeated body tokens between adjacent chunks | `51` |
| `--header-col` / `--header-text` | Per-row column or static document title/header prepended to each row or chunk | `None` |

`--resume` assumes source inputs, model, and chunk settings have not changed; write to a new output directory when changing them.

For per-package benchmark tables across all model packages, see the [`Full Silicon` README](../../README.md) and [cross-silicon benchmarks](../../docs/BENCHMARKS.md).

## Optimizer skill plugin & tests

`fast-shared` ships three canonical skills under `skills/` (also linked at the repo root under `.agents/skills/` for automatic workspace discovery):

- [`skills/apple-silicon-ml-optimizer/`](skills/apple-silicon-ml-optimizer/SKILL.md) — Apple Silicon M4/M5 optimization playbook, [12,032-entry M4/M5 capability matrix](skills/apple-silicon-ml-optimizer/references/m4-m5-capability-matrix.md), [Vision, Multimodal Embeddings & OCR Playbook](skills/apple-silicon-ml-optimizer/references/vision-and-ocr-playbook.md), and dead-ends registry.
- [`skills/frontier-ml-architect/`](skills/frontier-ml-architect/SKILL.md) — Frontier ML model architecture, quantization, KV compression, and post-training workflow.
- [`skills/frontier-math-prover/`](skills/frontier-math-prover/SKILL.md) — Lean 4 and C interval-arithmetic formal proving and verification workflow.

For multi-machine or hardware-aware GPU/CPU/ANE job queuing, pair `fast-shared` with [`fast-worker`](../fast-worker/README.md) (legacy `fast-gpu-queue` CLI callers can opt in via `FAST_WORKER_DELEGATE=1`):

```bash
claude --plugin-dir ./packages/fast-shared
python3 packages/fast-shared/skills/apple-silicon-ml-optimizer/scripts/query_capability_matrix.py --stats
.venv/bin/pytest -v packages/fast-shared/tests   # Requires --extra dev
```

## Limitations, Acknowledgments & License

- **Scope:** Verified on Apple M4 Pro (48 GB, macOS 26.6) and Base Apple M5 (24 GB, macOS 27.2.1). `ManagedHTTPServer` batches requests into completed JSON responses rather than token-by-token streaming.
- **Acknowledgments:** [`zm2231/pplx-context-mlx`](https://github.com/zm2231/pplx-context-mlx) (Copyright 2026 Merchantry LLC, MIT License) inspired the `proc_pid_rusage` OS footprint helpers, memmap `.safetensors` loader (`MappedEmbedding`), `tile_aligned_slices`, and MLX cache discipline.

**Michael Deeb** ([`@mikewolfd`](https://github.com/mikewolfd)) · **TealWolf Consulting LLC** · [MIT License](LICENSE).
