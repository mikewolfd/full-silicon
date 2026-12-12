# Vpack and five retrieval engines on Apple Silicon

## Dense retrieval on 100,000 MS MARCO passages

Each entry is the fastest measured setting for that engine and device that met the recall floor. Recall@10 is the fraction of the ten exact nearest passages recovered across 1,000 queries. Each percentage point represents 100 neighbor slots. A dash means the measured settings fell short.

[Every setting and its measured size](measurements.csv) · [Selected configurations, recall and size at each target](recall_targets.csv) · [Worker receipts](workers.csv)

### Batch throughput in queries per second

| Engine / device | M4 Pro ≥90% | M4 Pro ≥95% | M4 Pro ≥99% | M5 ≥90% | M5 ≥95% | M5 ≥99% |
| --- | --- | --- | --- | --- | --- | --- |
| compact / cpu | 16,293 | 16,293 | 6,363 | 12,557 | 12,557 | 6,387 |
| faiss / cpu | 23,294 | 13,260 | 10,515 | 10,502 | 9,739 | 9,739 |
| ivfpq4d / cpu | 38,656 | 25,991 | 12,426 | 31,338 | 18,522 | 7,866 |
| rabitqlib / cpu | 71,117 | 43,716 | 11,491 | 47,969 | 25,357 | 7,907 |
| sqlite_vec / cpu | 12 | 12 | 12 | 17 | 17 | 17 |
| turbovec / cpu | 10,086 | 10,086 | — | 11,275 | 11,275 | — |
| usearch / cpu | 15,417 | 7,972 | 978 | 21,847 | 9,290 | 1,102 |
| vpack / cpu | 12,955 | 11,611 | 11,611 | 12,063 | 11,131 | 11,131 |
| vpack / metal | 46,558 | 42,009 | 34,804 | 32,334 | 28,937 | 23,584 |

### Single-query median latency in milliseconds

| Engine / device | M4 Pro ≥90% | M4 Pro ≥95% | M4 Pro ≥99% | M5 ≥90% | M5 ≥95% | M5 ≥99% |
| --- | --- | --- | --- | --- | --- | --- |
| compact / cpu | 0.180 | 0.195 | 1.481 | 0.252 | 0.252 | 1.303 |
| faiss / cpu | 0.168 | 0.248 | 0.471 | 0.210 | 0.363 | 0.531 |
| ivfpq4d / cpu | 0.144 | 0.149 | 0.251 | 0.166 | 0.200 | 0.373 |
| rabitqlib / cpu | 0.062 | 0.097 | 0.326 | 0.077 | 0.135 | 0.414 |
| sqlite_vec / cpu | 75.465 | 75.465 | 75.465 | 59.689 | 59.689 | 59.689 |
| turbovec / cpu | 0.155 | 0.155 | — | 0.153 | 0.153 | — |
| usearch / cpu | 0.224 | 0.445 | 3.736 | 0.172 | 0.383 | 3.234 |
| vpack / cpu | 0.166 | 0.187 | 0.221 | 0.188 | 0.211 | 0.211 |
| vpack / metal | 0.353 | 0.368 | 0.368 | 0.430 | 0.461 | 0.461 |

### What the paired comparisons establish

Each of five warmed rounds alternated A–B–B–A. Both arms processed the same queries and recovered the same total number of top-ten neighbors. A mix of adjacent peer settings matched recall over whole 1,000-query batches. The ratio is vpack throughput divided by peer throughput in each round. The median ratio can differ from the ratio of the two medians.

| Mac | Vpack | Peer | Matched recall | Vpack q/s | Peer q/s | Median ratio | Round range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M4 Pro | CPU PQ R64 | FAISS PQ FastScan | 99.51% | 10,790 | 9,954 | 1.079 | 1.050–1.084 |
| M5 | CPU PQ R64 | FAISS PQ FastScan | 99.51% | 10,385 | 9,269 | 1.111 | 1.103–1.122 |
| M4 Pro | Metal 1-bit R200 | FAISS PQ FastScan | 99.22% | 14,990 | 10,223 | 1.481 | 1.320–1.594 |
| M4 Pro | Metal 1-bit R50 | RaBitQ SymqgIndex | 93.54% | 21,727 | 72,949 | 0.298 | 0.287–0.321 |
| M4 Pro | Metal 1-bit R100 | RaBitQ SymqgIndex | 97.48% | 20,596 | 33,269 | 0.594 | 0.531–0.662 |
| M4 Pro | Metal 1-bit R200 | RaBitQ SymqgIndex | 99.22% | 17,081 | 14,452 | 1.201 | 1.061–1.271 |
| M5 | Metal 1-bit R200 | FAISS PQ FastScan | 99.22% | 21,034 | 8,484 | 2.495 | 1.917–2.587 |
| M5 | Metal 1-bit R50 | RaBitQ SymqgIndex | 93.54% | 32,747 | 71,547 | 0.458 | 0.446–0.510 |
| M5 | Metal 1-bit R100 | RaBitQ SymqgIndex | 97.48% | 25,780 | 32,980 | 0.782 | 0.728–0.784 |
| M5 | Metal 1-bit R200 | RaBitQ SymqgIndex | 99.22% | 21,242 | 12,740 | 1.667 | 1.514–1.800 |

[CPU R64 paired rounds](../vpack_faiss_msmarco_r64_100k_headroom.json) · [Metal paired rounds](paired.json) · [Earlier synthetic codec and depth sweep](../vpack_faiss_codec_depth_100k_headroom.csv)

### Metal and CPU by codec

Fastest measured batch setting for each codec at ≥99% recall. The measurements file includes each depth, both query precisions for GW1B, and all twelve L5 encoder, companding and alpha combinations.

| Codec | M4 Pro CPU | M4 Pro Metal | M5 CPU | M5 Metal |
| --- | --- | --- | --- | --- |
| gw1b_fwht | 7,733 · gw1b_fwht/q1/R=200 · 99.22% | 34,804 · gw1b_fwht/q1/R=200 · 99.22% | 5,588 · gw1b_fwht/q1/R=200 · 99.22% | 23,584 · gw1b_fwht/q1/R=200 · 99.22% |
| pq4d_c16 | 11,611 · pq4d_c16/R=50 · 99.09% | 13,000 · pq4d_c16/R=50 · 99.09% | 11,131 · pq4d_c16/R=50 · 99.09% | 10,121 · pq4d_c16/R=50 · 99.09% |
| e8_2b | 1,442 · e8_2b/R=50 · 99.99% | 11,044 · e8_2b/R=50 · 99.99% | 843 · e8_2b/R=20 · 99.07% | 7,685 · e8_2b/R=20 · 99.07% |
| l5_r4 | 817 · l5_r4/B2_4x2/none/1a/R=20 · 99.90% | 3,104 · l5_r4/B2_4x2/dg_65_75/4a/R=50 · 99.99% | 515 · l5_r4/B2_1x1/none/1a/R=20 · 99.83% | 8,111 · l5_r4/B2_1x1/none/4a/R=20 · 99.87% |

## Multi-vector retrieval

MaxSim sums the best document-token match for each query token. The real workload uses 256 MS MARCO passages, 6,141 contextual token vectors and 16 queries with eight tokens each. The synthetic workload uses 1,000 documents, 32,000 token vectors and 16 queries with sixteen tokens each. Each table entry gives queries/s at ≥95% recall against exhaustive FP32 MaxSim on that fixture. The four window aggregations use a single query vector with a separate exact reference for each aggregation. Their rows are in the measurements file under `window`. Size for these workloads is per token vector.

### MS MARCO contextual tokens

| Engine or codec | Device | M4 Pro q/s | M5 q/s |
| --- | --- | --- | --- |
| ivfmaxsim | cpu | 2,796 | 3,148 |
| numpy | cpu | 725 | 1,051 |
| e8_2b | cpu | 1,723 | 2,271 |
| e8_2b | metal | 2,456 | 26,887 |
| gw1b_fwht | cpu | 5,550 | 6,209 |
| gw1b_fwht | metal | 10,310 | 30,661 |
| l5_r4 | cpu | 1,437 | 1,723 |
| l5_r4 | metal | 1,666 | 29,186 |
| pq4d_c16 | cpu | 3,041 | 3,361 |
| pq4d_c16 | metal | 4,436 | 29,331 |

### Synthetic token vectors

| Engine or codec | Device | M4 Pro q/s | M5 q/s |
| --- | --- | --- | --- |
| ivfmaxsim | cpu | 4,512 | 4,857 |
| numpy | cpu | 353 | 490 |
| e8_2b | cpu | 1,839 | 2,043 |
| e8_2b | metal | 1,968 | 2,169 |
| gw1b_fwht | cpu | 3,671 | 4,198 |
| gw1b_fwht | metal | 11,339 | 18,715 |
| l5_r4 | cpu | 1,322 | 1,475 |
| l5_r4 | metal | 1,381 | 1,542 |
| pq4d_c16 | cpu | 4,513 | 5,094 |
| pq4d_c16 | metal | 7,406 | 13,165 |

## Revisions, filters and scale

The former `dp/integration` branch merged and its named ref is gone. The revision comparison uses its last merged tip `937e2e05` and main `aa350724`. Both use the public dense search API with the same PQ codec, native thread budget, real data and timing driver. Single-run throughput differences are descriptive.

| Mac | R | Integration q/s | Main q/s | Main change | Integration / main recall |
| --- | --- | --- | --- | --- | --- |
| M4 Pro | 0 | 10,966 | 11,645 | 6.2% | 74.59% / 74.59% |
| M4 Pro | 64 | 8,174 | 10,695 | 30.8% | 99.51% / 99.51% |
| M5 | 0 | 13,463 | 13,469 | 0.0% | 74.59% / 74.59% |
| M5 | 64 | 9,402 | 11,082 | 17.9% | 99.51% / 99.51% |

The same two revisions also ran the synthetic multi-vector workload at 50 candidates. Each batch contained 16 queries.

| Mac | MaxSim setting | Device | Integration q/s | Main q/s | Integration / main recall |
| --- | --- | --- | --- | --- | --- |
| M4 Pro | gw1b_fwht/q1/R=50 | cpu | 1,581 | 2,530 | 100.00% / 100.00% |
| M4 Pro | gw1b_fwht/q1/R=50 | metal | 1,678 | 11,339 | 100.00% / 100.00% |
| M4 Pro | gw1b_fwht/q4/R=50 | cpu | 1,190 | 3,520 | 100.00% / 100.00% |
| M4 Pro | gw1b_fwht/q4/R=50 | metal | 933 | 4,467 | 100.00% / 100.00% |
| M4 Pro | pq4d_c16/q4/R=50 | cpu | 2,060 | 4,513 | 100.00% / 100.00% |
| M4 Pro | pq4d_c16/q4/R=50 | metal | 1,516 | 7,081 | 100.00% / 100.00% |
| M5 | gw1b_fwht/q1/R=50 | cpu | 1,768 | 2,968 | 100.00% / 100.00% |
| M5 | gw1b_fwht/q1/R=50 | metal | 1,408 | 14,782 | 100.00% / 100.00% |
| M5 | gw1b_fwht/q4/R=50 | cpu | 1,356 | 3,961 | 100.00% / 100.00% |
| M5 | gw1b_fwht/q4/R=50 | metal | 1,338 | 5,316 | 100.00% / 100.00% |
| M5 | pq4d_c16/q4/R=50 | cpu | 2,285 | 4,937 | 100.00% / 100.00% |
| M5 | pq4d_c16/q4/R=50 | metal | 1,225 | 7,686 | 100.00% / 100.00% |

The earlier 153-cell smoke validator recorded 14 native bitset-filter calls and zero fallbacks across seven compact modes and both filter APIs. The 100K timed filter uses even-numbered passage rows, checks every returned ID against the allow-list, and recomputes exact neighbors over the allowed half. Filter timings, CPU backend and 1/4/8-thread sensitivity, window aggregation, and the stage-one FastScan flag are in the measurements file. The flag test scores 16 distinct queries independently. Metal dispatch ignores that CPU flag.

### One million real passages

Ten contiguous 100K shards bound memory. Each shard has its own PQ codebook and reranks the stated number of candidates before the global top ten are merged. Both engines use the same shards, same dev queries and a new exact reference over all one million passages.

| Mac | Engine | ≥90% q/s | ≥95% q/s | ≥99% q/s |
| --- | --- | --- | --- | --- |
| M4 Pro | vpack | 1,225 (R10) | 1,225 (R10) | 1,225 (R10) |
| M4 Pro | faiss | 1,079 (R10) | 1,079 (R10) | 1,079 (R10) |
| M5 | vpack | 834 (R10) | 834 (R10) | 834 (R10) |
| M5 | faiss | 676 (R10) | 676 (R10) | 676 (R10) |

### Single-query latency on one 1M-passage index

Both devices searched the same global PQ index and reranked 64 candidates. Each recovered 9,951 of 10,000 exact neighbors. The table gives the median of five paired rounds with four threads and headroom. [Per-round latencies and worker receipts](../vpack_1m_single_query_metal_vs_cpu_headroom.json)

| Mac | CPU p50 (ms) | Metal p50 (ms) | Metal / CPU latency |
| --- | --- | --- | --- |
| M4 Pro | 1.112 | 2.069 | 1.87 |
| M5 | 1.714 | 2.736 | 1.60 |

## Measurement details

- The dense fixture is the first 100,000 passages from the first MS MARCO shard and 1,000 distinct sampled dev queries at 1,024 dimensions. Both Macs verified SHA-256 hashes for corpus, queries and exact top-ten IDs. Timers exclude index building and dataset I/O. Recall measures agreement with exact embedding neighbors. The benchmark does not score human relevance judgments. [Dataset revision](https://huggingface.co/datasets/CohereLabs/beir-embed-english-v3/tree/f018922a46a51388348a307ec2fef28019a33026/msmarco)
- On M4 Pro, CPU-only four-thread jobs can run alongside GPT-OSS on the GPU. One vpack job at a time uses the dedicated CPU queue. The worker receipts give the seconds each whole job overlapped the tracked GPT-OSS GPU follow-ups. Both chips use shared memory, so overlap can affect cross-chip timing comparisons.
- Four CPU threads and headroom admission apply to the headline tables. Metal uses the GPU, with a 5 GiB MLX limit and 64-query tiles for dense search. Dense CPU search uses the native FP16 reranker. SQLite executes one SQL query at a time and uses one thread. The 1- and 8-thread runs are labeled separately. The batch timings use median elapsed time, and single-query p50/p99 are sample latencies. Batch p50/p99 per query are amortized batch values.
- Scanned bytes describe the first-stage representation or the adapter estimate. Total bytes include the configured rerank store. Neither is measured DRAM traffic. Graph sizes are estimates. IVF bytes scanned depend on the probed list fraction. Build time and process peak RSS are reported separately. Resident memory can also include allocator caches and GPU buffers. GW1B at 1,024 dimensions reports 130 first-stage bytes and 2,178 total bytes/vector with FP16 reranking. FAISS PQ with FP32 refinement reports 128 and 4,224 bytes/vector.
- The compact MRL (Matryoshka) arm truncates the dense vectors to their first 512 dimensions. Its recall is measured directly. The Cohere dataset provides no verified training guarantee for this prefix.
- Real MaxSim uses the final contextual BERT output of BAAI/bge-base-en-v1.5 at revision `a5beb1e3`. Documents keep up to 24 non-special wordpieces. Queries use the first 16 eligible dev texts with at least eight wordpieces and keep eight. The 768-dimensional vectors were normalized, zero-padded to 1,024 and stored in FP16. All engines and the FP32 exact reference use those same saved values. These are separate inputs from the Cohere dense vectors.
- Earlier evidence includes the 20K smoke, the two-chip synthetic codec sweep, and five paired CPU R64 rounds per chip on real data. The smoke had zero failed cells and two warnings about invalid parameter handling. No invalid parameters enter the measured configurations.

## Website verdict

On 100,000 real MS MARCO passage embeddings, vpack’s four-thread PQ search with 64 rerank candidates delivered 7.9% higher batch throughput on M4 Pro and 11.1% higher on M5 than FAISS PQ FastScan with FP32 refinement, at identical 99.51% recall@10. Each result held across five paired rounds. The vpack one-bit format reads 130 bytes per 1,024-dimensional vector in its initial scan and stores about 2,178 bytes per vector with FP16 reranking. Engine, device, batch size and recall target all affect which setting performs best.
