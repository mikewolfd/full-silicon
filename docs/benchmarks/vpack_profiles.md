# Pick vpack settings for a workload

Use `scripts/bench_vpack_peers.py profiles` to rank a focused set of settings on the target Mac. Use [matrix](vpack_matrix.md) for exhaustive validation within a finite grid. These profiles measure warm retrieval with precomputed queries. They exclude embedding, model generation, queue time and index construction.

## Decision rules

Each row must meet its recall floor and stay below its 95th percentile (p95) latency limit per call. The benchmark ranks the remaining rows by the objective below, then by median latency. A measured profile with no qualifying row returns `null`. The report lists unmeasured profiles separately under `missing`. Treat small timing differences as ties until repeated on the deployment machine.

Use `selected` to answer which run met a specific requirement. Use `tradeoffs` to see alternatives that improve the workload objective, recall, p95 call time or index size without another measured setting matching or beating them on every dimension. Failed correctness checks always exclude a row. For example, a missed lookup deadline may matter for autocomplete while a few extra microseconds may buy substantially more coverage for a local assistant. The [application recommendations](../../scratch/vpack_profile_evidence/README.md) explain where the shipped choice differs from the fastest qualifier.

| Use | Run group | Recall@10 | p95 | Objective and checks |
| --- | --- | ---: | ---: | --- |
| Interactive search | dense | 98% | 1 ms | Lowest median time for one lookup |
| Local retrieval for a language model | dense | 99% | 5 ms | Lowest median time for one lookup |
| Agent memory | memory | 99% | 1 ms | Lowest median time to append 250 rows across four appends. Require all 100 sampled new IDs to appear in self-searches |
| Vocabulary resolution | vocabulary | 99.9% | 2 ms | Most correct first choices, zero wrong automatic choices and zero accepted random negatives. Report abstentions |
| Hybrid keyword and semantic search | hybrid | 99% dense | 20 ms | Highest development ranking quality (nDCG@10). Report test quality separately |
| Bulk lookup | bulk | 99% | — | Highest sustained queries per second across batches of 16, 64 and 256 |
| Offline distribution | dense | 95% | 10 ms | Smallest serialized index including reranking data |
| Filtered search | filtered | 99% eligible | 5 ms | Lowest median time with zero forbidden results. Separate winners for 128, 10,000 and 50,000 eligible rows |
| Opt-in masked search | filtered | 99% eligible | 5 ms | Compare masks and ID arrays at 10,000 eligible rows separately from ordinary filtered search |
| High precision | dense, precision | 99.9% | 50 ms | Highest recall. Separate single-vector and multi-vector (MaxSim) results |
| Million-passage search | large_ivf, large_tune, large_scan | 95%, 99% | 20 ms | Lowest median time at each floor on one index. Compare inverted lists with a compressed full scan |

## Run on each machine

Use a checkout with the development environment installed. Set `LEGAL_NPZ` to the local LegalBench archive. The default cache root is `$HOME/.cache/fast-silicon`. Override it with `--root`. Use a fresh results directory and keep a separate file per job. The following commands run on a local worker with the fixtures on that machine.

```sh
set -e
out=$(mktemp -d)
mkdir "$out/runs"
for group in dense bulk memory filtered vocabulary hybrid large_ivf large_tune large_scan precision
do
  .venv/bin/fast-worker run --profile bench --cpu-cores 4 --cpu-threads 4 --quiesce headroom \
    --mem-gb 9 --workload-class cpu_compute --sync none --cwd "$PWD" \
    -e FAST_SILICON_CPU_ONLY=1 -e OMP_NUM_THREADS=4 -e VECLIB_MAXIMUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 \
    -- .venv/bin/python scripts/bench_vpack_peers.py profiles --group "$group" \
    --legal "${LEGAL_NPZ:?set LEGAL_NPZ}" --output "$out/runs/$group.json"
done
.venv/bin/fast-worker run --profile bench --cpu-cores 4 --cpu-threads 4 --quiesce headroom \
  --mem-gb 5 --sync none --cwd "$PWD" \
  -e OMP_NUM_THREADS=4 -e VECLIB_MAXIMUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 \
  -- .venv/bin/python scripts/bench_vpack_peers.py profiles --group bulk --metal --output "$out/runs/metal.json"

.venv/bin/python scripts/bench_vpack_peers.py profiles --group report \
  --inputs "$out/runs"/*.json --output "$out/selected.json"
```

Use `--group list` to print the targets without loading the fixtures. For a lab, follow the [worker bundle instructions](../../packages/fast-worker/README.md#multi-machine-lab-mode). Include the benchmark Python files, `scripts/bench_lib`, `scripts/bench_vpack_fiqa.json` and fast-shared sources. Collect the JSON artifact from each job. Pass both chips' files to one report command. Supply one run per group, device and chip. The report recomputes all winners from the candidate rows. It rejects mismatched worker settings when supplied and lists files missing worker evidence. For verified results attach the receipt fields `cores` (requested CPU cores), `quiesce_mode` and `exit_code` under `worker` in each input.

## Fixtures and interpretation

- `msmarco_cohere_v3_100k_dev1k_v1` contains `corpus.npy`, `queries.npy`, `gt_ids.npy` and `meta.json` with file hashes. Use the first 100,000 MS MARCO embeddings from CohereLabs/beir-embed-english-v3, revision `f018922a46a51388348a307ec2fef28019a33026`, and 1,000 development queries sampled without replacement with NumPy seed 64, sorted in source order. Reference neighbors use normalized vectors and double-precision accumulation. Recall counts matching IDs among the first ten, independent of order. Human relevance requires a separate evaluation.
- `vc72_msmarco_cohere_1m` holds the million-row corpus and its own neighbor IDs for the same queries, with file hashes in `sha.json`. The inverted index trains 128 lists on the first 100,000 vectors, then appends nine blocks into that same index.
- The dense and vocabulary groups write and reopen a digest-verified file. Vocabulary pairs adjacent passage rows under a shared ID. It tests 1,000 perturbed vectors and 1,000 random negatives. Recall counts positive probes containing the expected ID in the top ten. A small first-to-second score gap can send the result for review. Time covers positive searches. Calibrate the score floor and gap on real terms and hard negatives before use.
- Filtered search computes independent double-precision neighbors within each allowed set for the same 128 sampled queries. It checks every returned ID. Memory checks append visibility independently of search recall.
- `vpack_fiqa` contains `corpus.parquet`, `queries.parquet` and matching vector arrays under `eg2` and `pplx`. The [judgment file](../../scripts/bench_vpack_fiqa.json) records the BeIR/fiqa-qrels revision, hashes and labels mapped to sampled row numbers. Only queries with a retained positive count toward normalized discounted cumulative gain (nDCG), which rewards placing relevant passages near the top. This sample covers 50,000 passages, 35 development queries and 52 test queries. The size field covers the dense index only.
- The LegalBench-RAG archive needs `lb2_sub_vecs`, `lb2_chunk4k_offsets`, `lb2_qp_vecs` and `lb2_qp_offsets`. The reference sums the best passage-vector similarity for each query vector. This checks agreement with exhaustive MaxSim.
- All dense queries including any short final batch count toward quality. Only full batches count toward throughput. Timings use deterministic samples and at least three passes by default. The 256-query batch uses at least 32 timed calls. Repeat with `--repeats` for longer measurements. The bulk group compares Metal with CPU. The separate `selector` control checks grouped9 PQ4D R128 at batches 1, 2, 4 and 7 through 16, with optional `--metal`. It does not compete for a preset.

Search groups using `measure` record wrapper dispatch on the first quality block, before timing, and hash both IDs and scores. For `large_ivf` and `large_tune`, pass `--require-native-ivf` to reject a missing native batch scan or FP16 reranker before timing. The older IVF implementation on this branch will fail that check. Reports reject mixed source hashes and refuse to pool unversioned runs. The hash covers the profile driver, matrix utilities and fast-shared Python sources including embedded kernel code. It does not identify the compiler or operating system.

## Use the measured settings in an application

New shared v3 builds use `pq4d_c16` and FP16 refinement. Dense queries rerank 64 candidates by default. PQ4D FP16 MaxSim reranks 128. Contrastive MaxSim keeps 32 candidates by default. An explicit depth wins over the stored v3 depth. Other codecs keep their previous 100/32 depths. The v2 writer and encoder-specific builders retain their own format and codec defaults.

```python
from fast_shared import vpack_profile

profile = vpack_profile()  # general, CPU
index = profile.build(passages)
ids, scores = profile.search(index, query, k=10)

bulk = vpack_profile("bulk", metal=True)
gpu_index = bulk.build(passages)  # CPU encoding, Metal search
for start in range(0, len(queries), bulk.batch):
    ids, scores = bulk.search(gpu_index, queries[start:start + bulk.batch])
```

Use `profiles --group list` to print resolved options. Pass `chip="M5"` for the tested base M5 overrides. With no chip the resolver uses the M4 Pro settings. The batch value is a suggestion and does not buffer requests. Explicit Metal requires availability. On CPU use `bulk` without the Metal flag. Choose general R64 for a balance of speed and recall. For `local_rag`, R128 recovered 9,991 of 10,000 reference neighbors on a separate query set. Profiles do not configure the generator.

- Use `interactive`, `agent_memory`, `offline` or `high_precision` for those workloads. For `high_precision_maxsim` supply `doc_offsets` to build and a token matrix to search. No probabilistic pruning is enabled.
- Pass `documents` and `eligible` to `vpack_profile("filtered", ...)` for the measured 100K filter sizes. Always supply the actual `allow_ids` or `allow_mask` to search. Counts do not grant access. Other sizes use PQ FP16 R64. For repeated searches over a moderate subset, `filtered_fast` selects grouped9 R256 and requests native masked scanning. Pass the filter on every call. It can change results near ties. The existing `filtered` profile retains full refinement for the measured 10K case. Use the profile search method after loading a file because the mask and scan preference are per-request options.
- For `hybrid`, construct `profile.pipeline(index, bm25_index)` and call its search method with text and vectors. For `vocabulary` pass `**profile.write_kwargs` to `write_vpack` with the actual resource ID mapping and open it with `CompactRetrievalSemanticIndex.from_vpack`. The v3 writer stores the profile depth. For v2, pass `rerank_top_r=profile.depth` when opening. Calibrate acceptance thresholds on real terms. Search over raw vectors returns row IDs.
- `large` and `large_99` use 128 inverted lists on the million-passage workload. `large_low_memory` uses a grouped9 full scan at R128. Choose it when the measured IVF build peak of about 12.4 GiB is too high. Measured recall on this fixture does not guarantee recall on new data.

### Web search with a downloadable index

Choose `web_search` for a web service that distributes a compressed record index and combines keyword and vector search. It uses PQ4D with Packed10 refinement, reranks 384 candidates per index, then combines 100 vector and 100 BM25 keyword results with normalized score weights of 1.0 and 0.25. Keep both indexes in the same row order.

```python
from fast_shared import BM25Index, open_vpack_v3, vpack_profile, write_vpack

profile = vpack_profile("web_search")
write_vpack("records.vpack", vectors, **profile.write_kwargs)
keywords = BM25Index(texts)
with open_vpack_v3("records.vpack") as pack:
    search = profile.pipeline(pack.index, keywords)
    ids, scores = search.search(query_text, query_vector, k=10)
```

On a 1.49 million record BGE Small sample, Packed10 used 815 MB locally and 457 MB after Zstandard level 3. Grouped9 used 812 MB locally and 516 MB compressed. These figures cover the vector files and refinement data only. Apply compression separately for transport and decompress before opening. The application supplies the query encoder, keyword index and any exact identifier overrides. The [Chrome demo](../../packages/fast-shared/examples/vpack-webgpu/README.md) reads PQ4D/Packed10 and one-bit files and times CPU and WebGPU scans locally.

The native pipeline uses CPU for fewer than eight queries and Metal for larger batches when available. It runs each request immediately. On the M4 Pro with 33 record shards, CPU was faster for one and two queries, four varied by run, and Metal won at eight and sixteen. The threshold is a measured default for this workload. Use `metal=False` to force CPU and `metal=True` to require Metal. Automatic mode retries a failed Metal dispatch on CPU and keeps that pipeline on CPU. Both paths read the same file. Embedding and keyword scoring are independent of this setting.

Benchmark CPU first with `FAST_SILICON_CPU_ONLY=1`. Then compare the same files and queries with Metal enabled, recording actual dispatch, batch size and ranking changes.
