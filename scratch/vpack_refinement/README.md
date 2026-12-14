# Dense document refinement at matched recall

The v3 writer supports opt-in `rerank_precision="packed10"` with dense `pq4d_c16`. At 100,000 MS MARCO passages and 1,024 dimensions, the complete index and external refinement occupy 142,605,696 bytes. FP16 occupies 219,205,504 bytes. Four-thread CPU and Metal runs recovered exactly 9,951 of 10,000 reference neighbors for both configurations on both Macs. At that recall the original single-threaded packed decoder added CPU time. Metal single-query latency improved on the M4 Pro and changed by 0.013 ms on the M5. Both runs saw zero swap growth. The worker recorded fair thermal state on the M4 Pro and nominal on the M5.

Wall times below are milliseconds. Each pair gives FP16 / packed10. Recall is the measured hit count for each arm on that machine. The BGE and EmbeddingGemma 2 rows show the lower target that both arms reached.

| Data and Mac | Hits / possible | CPU, one | CPU, 16 | Metal, one | Metal, 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MS MARCO 100K, M4 Pro | 9,951 / 10,000 | 0.236 / 0.274 | 1.619 / 2.034 | 1.228 / 1.075 | 2.220 / 2.237 |
| MS MARCO 100K, M5 | 9,951 / 10,000 | 0.383 / 0.434 | 2.798 / 3.382 | 0.529 / 0.542 | 1.863 / 1.826 |
| FiQA FastPplx, M4 Pro | 5,095 / 5,120 | 0.182 / 0.214 | 1.028 / 1.328 | 0.831 / 0.863 | 1.414 / 1.355 |
| FiQA FastPplx, M5 | 5,095 / 5,120 | 0.269 / 0.300 | 1.604 / 2.013 | 0.743 / 0.594 | 1.725 / 1.842 |
| FiQA BGE, M4 Pro | 5,069 / 5,120 | 0.146 / 0.203 | 0.463 / 0.939 | 0.549 / 0.558 | 0.917 / 1.004 |
| FiQA BGE, M5 | 5,069 / 5,120 | 0.199 / 0.272 | 0.642 / 1.225 | 0.519 / 0.535 | 0.978 / 1.016 |
| FiQA EmbeddingGemma 2, M4 Pro | 5,069 / 5,120 | 0.155 / 0.187 | 0.679 / 0.981 | 0.698 / 0.713 | 2.051 / 2.081 |
| FiQA EmbeddingGemma 2, M5 | 5,069 / 5,120 | 0.232 / 0.263 | 1.045 / 1.390 | 0.767 / 0.692 | 1.562 / 1.744 |

Results depend on the embedding model. Packed10 at depth 512 reached 5,077 of 5,120 neighbors with BGE-small on FiQA and 5,090 with EmbeddingGemma 2. Both fell short of 99.51%. FastPplx reached 5,095 at depth 52 with packed10. FiQA uses 512 real development queries distinct from the passages. BGE has 20,000 passages at 384 dimensions. EmbeddingGemma 2 and FastPplx each have 50,000 at 512 and 1,024 dimensions respectively. FastPplx includes 35 all-zero documents.

## Measurement

`public_benchmark.py` builds two complete v3 indexes from the same normalized passages, writes them, verifies their digests, reopens them and checks that their first-stage codes agree. It measures ordinary `search_dense` calls including CPU preparation, scan, candidate selection, refinement, synchronization and delivery of the result. The timed sample contains eight seeded batches of 16 queries. Four interleaved passes per arm supply the median of pass means. The JSON also retains individual pass times and latency percentiles. A batch latency covers all 16 queries.

To compare exactly equal measured recall, the harness selects two fixed rerank depths and applies them to consecutive batches by position. It replays the full query set to verify the hit counts. It also calibrates on one seeded half of the queries and applies those settings to the other half. On the independent MS MARCO half, FP16 recovered 4,972 of 5,000 neighbors and packed10 recovered 4,974 on the M4 Pro and 4,973 on the M5. The full-set match estimates latency at equal observed quality. The half split measures how the selected settings transfer to unseen queries.

MS MARCO uses the 100K Cohere BEIR fixture with 1,000 development queries and its published exact cosine neighbors, accumulated in FP64. FiQA uses exhaustive normalized FP32 cosine with document-row tie breaking. All timed jobs requested four threads and headroom. The scan can use all four CPU threads. The original packed10 measurements used one CPU refinement thread. The current CPU decoder also distributes large shortlists across the configured thread budget. Metal scores the shortlist directly. Files named `public` hold normal entry-point results. Files named `int8` hold row-symmetric INT8 comparisons with the same PQ4D shortlist. The earlier M5 `int10` and `fused` receipts diagnose decode overhead before integration.

Each receipt identifies the worker job, source bundle, command digest, hardware, thermal state, swap delta, input hashes, sizes, raw timings and recall. `ceiling.py` measures exhaustive FP16 and INT8 document scoring without first-stage pruning.

## Smaller refinement formats under evaluation

At 1,024 dimensions, signed 8-bit coordinates with one FP16 scale per 64 values need 1,056 bytes per passage for refinement, compared with 1,282 for packed10 and 2,048 for FP16. In exhaustive scoring, the grouped 8-bit variant recovered 9,969 of 10,000 neighbors on MS MARCO and 5,101 of 5,120 on FastPplx. It recovered 5,033 on BGE and 5,029 on EmbeddingGemma, both below the 5,095-hit target. The exhaustive test gives every passage a chance to rank. The shortlist test checks what happens after PQ4D has selected candidates. [Precision study](../../docs/benchmarks/vpack_grouped_refinement_headroom.json)

After PQ4D candidate selection, nine-bit coordinates with a scale per 16 coordinates reached 2,549/2,560 held-out neighbors on both BGE and EmbeddingGemma and 2,550/2,560 on FastPplx. The depth selected on the development half was 512, 128 and 64 respectively. On MS MARCO, the selected depth of 64 recovered 4,966/5,000 held-out neighbors, below 99.51%. The format needs 1,280 bytes per 1,024-dimensional passage for refinement. `grouped_metal.py` measures this in-memory candidate through Metal search against FP16 at equal observed recall.

On M5 the grouped9 v3 index, including its external refinement file, recovered the same 99.51% measured recall as FP16 on all four datasets through both CPU and Metal search. At 100K × 1,024 on MS MARCO, the complete files shrank from 219,205,504 to 142,405,696 bytes (35.0%). Metal single-query latency was 0.536 ms for FP16 and 0.535 ms for grouped9. Batch latency for 16 queries was 1.851 and 1.858 ms respectively. CPU single-query latency increased from 0.384 to 0.440 ms. The independent 500-query half recovered 4,972 neighbors with FP16 and 4,974 with grouped9 out of 5,000. [Public mmap timings, sizes and held-out results](../../docs/benchmarks/vpack_grouped9_public_headroom.json)

For batches of 16, sharing four CPU threads across the packed10 shortlist improved complete public search by 1.13×, 1.28× and 1.38× at depths 64, 128 and 256 on M4 Pro. The corresponding M5 ratios were 1.10×, 1.20× and 1.33×. All compared result IDs and score bits matched. At a single query and depth 256, the gain was 1.13× on M4 Pro and 1.08× on M5. [Production paired CPU timings](../../docs/benchmarks/vpack_packed10_cpu_scoring_headroom.json)

The exhaustive INT8 reference recovered 4,962 of 5,120 BGE neighbors, 4,987 of 5,120 EmbeddingGemma 2 neighbors, 5,097 of 5,120 FastPplx neighbors and 9,949 of 10,000 MS MARCO neighbors. Only FastPplx clears the 99.51% target with rowwise symmetric INT8 on these fixtures. The FP16 reference recovered 5,116, 5,116, 5,119 and 9,999, respectively. The independent Linux arm64 native CPU smoke test passed six packed10 cases, with the two Metal cases skipped, in worker job `job-f7850c8faec5`.

On M4 Pro the 100K grouped9 files had the same size as on M5. At the settings calibrated to 99.51% recall, FP16 and grouped9 took 1.900 and 2.085 ms per Metal batch of 16. Their single-query times using the same depth schedule were 1.035 and 0.897 ms. CPU took 1.603 and 1.747 ms per batch, and 0.235 and 0.265 ms for a single query. These 100K studies check full-set recall with batches of 16. The 1M study also replays every single query at the exact matched count. [Both-Mac results](../../docs/benchmarks/vpack_grouped9_public_headroom.json)

## One million passages

The 1M MS MARCO fixture shares 1,000 queries with the 100K benchmark and uses exhaustive top-ten reference IDs for the full corpus. On M5, the complete single index and external sidecar required 2,192,005,504 bytes with FP16 or 1,424,005,696 bytes with grouped9. The two formats produced identical first-stage code hashes. Reopening one index at a time and issuing real CPU and Metal queries at R512 peaked at 2,407 MiB with FP16 and 1,734 MiB with grouped9. [Measured file sizes and process footprints](../../docs/benchmarks/vpack_1m_single_resident_memory.json)

Run `python scratch/vpack_refinement/serial_million.py paired` under four-thread benchmark headroom to compare latencies at equal observed recall. This harness opens one complete index per pass, warms its search path and times only the public search call. It checks single-query and batch-of-16 recall independently, calibrates a separate policy on half the queries for the holdout result, and runs two passes per arm in each of four alternating rounds.

Both Macs wrote identical complete file sizes for the two formats. Grouped9 saved 768 MB per million passages (35.0%). At equal observed recall, median Metal latency changed by at most 0.004 ms for one query and 0.032 ms for a batch of 16. Single-query CPU latency increased by 0.041–0.042 ms.

| Mac | Device | FP16, one (ms) | Grouped9, one (ms) | FP16, 16 (ms) | Grouped9, 16 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 Pro | CPU | 1.194 | 1.236 | 13.083 | 13.008 |
| M4 Pro | Metal | 2.052 | 2.056 | 12.169 | 12.171 |
| M5 | CPU | 2.721 | 2.762 | 18.571 | 18.570 |
| M5 | Metal | 2.789 | 2.790 | 14.880 | 14.848 |

Each cell reports the median of eight pass medians. Each timed pass recovered exactly 9,951 of 10,000 reference neighbors. A separate depth schedule fitted on the first half of the queries recovered 4,953/5,000 (99.06%) with FP16 and 4,950/5,000 (99.00%) with grouped9 on the M4 Pro. On M5 the corresponding held-out results were 4,957/5,000 (99.14%) and 4,954/5,000 (99.08%). On each machine these held-out counts were identical across CPU, Metal and both batch shapes. Both jobs had zero swap growth. The worker reported fair thermal state on M4 Pro and nominal on M5. These receipts use four ABBA rounds. Subsequent harness runs alternate ABBA and BAAB. [Full 1M timings, held-out counts and worker receipts](../../docs/benchmarks/vpack_grouped9_public_1m_headroom.json)

## CPU refinement allocations

The native packed10 and grouped9 scorers read scales by document ID directly from the index. At 16 queries and 4,096 candidates per query on M4 Pro, peak Python allocations inside the scoring call fell from 853,588 to 263,460 bytes for packed10 and from 591,348 to 263,460 bytes for grouped9. The returned FP32 score matrix alone occupies 262,144 bytes. Invalid candidate IDs returned negative infinity. All score bits matched the previous scorer.

The four-thread M4 Pro public search on 100,000 MS MARCO passages returned the same top-ten IDs and scores for all 96 sampled queries. Across single queries and batches of 16 at depths 64 and 256, median paired speed ratios ranged from 0.991× to 1.033×. On M5, the same eight public search comparisons ranged from 0.995× to 1.048× and preserved every ID and score bit. At 16 queries and 4,096 candidates, peak Python allocations on M5 fell from 853,540 to 263,364 bytes for packed10 and from 591,300 to 263,364 bytes for grouped9. The most consistent benefit on both Macs was the reduction in temporary memory. Linux ARM64 and translated x86-64 each passed 15 CPU cases, including bitwise conversion of every positive finite binary16 scale. [Measurements and raw rounds](../../docs/benchmarks/vpack_direct_refinement_scales_headroom.json)

To reproduce the paired comparison, put the two baseline Python modules in an empty temporary directory and pass its path to the probe from the repository root. Run each timing command under four-thread worker headroom on a machine with the 100K MS MARCO fixture.

```sh
baseline_dir=$(mktemp -d)
for module in _vpack_packed10 _vpack_grouped9; do
    git show "5cab665e:packages/fast-shared/src/fast_shared/${module}.py" > "$baseline_dir/${module}.py"
done
python scratch/vpack_refinement/scale_gather_probe.py "$baseline_dir"
python scratch/vpack_refinement/scale_gather_probe.py "$baseline_dir" --public
```

## Recall on 1,000 new queries

On M4 Pro, the depths previously calibrated to 99.51% recall recovered 9,950 of 10,000 exact neighbors with FP16 and 9,949 with grouped9 on a disjoint set of 1,000 queries. On M5, the original settings recovered 9,953 with each format. A fixed depth of 128 cleared the 99.51% target with both formats on both Macs. CPU and Metal returned the same aggregate hit counts and the same distribution of hits per query. These counts measure overlap with the ten exact neighbors of the 1M MS MARCO corpus.

| Mac and precision | Original depth | Recall at original depth | Recall at R128 | Recall at R256 |
| --- | ---: | ---: | ---: | ---: |
| M4 Pro FP16 | 64 | 99.50% | 99.88% | 99.93% |
| M4 Pro grouped9 | 69 | 99.49% | 99.78% | 99.83% |
| M5 FP16 | 65 | 99.53% | 99.88% | 99.93% |
| M5 grouped9 | 69 | 99.53% | 99.78% | 99.83% |

On each Mac at R128, FP16 returned all ten reference neighbors for 988 of the 1,000 queries. Grouped9 did so for 978. The two formats use the same first-stage codebook on each machine. Each index reopened through the authenticated v3 reader. All four disjoint-query jobs used four threads and headroom with zero swap growth. [Exact counts and query hit distributions](../../docs/benchmarks/vpack_disjoint_queries_1m_headroom.json)

The source is the revision-pinned MS MARCO development query file. The sampler first reconstructs all 1,000 original query rows and verifies their embeddings against the prior fixture. It then excludes those rows, repeated normalized text and repeated source embedding bytes. The FP64 reference ranks every passage and breaks ties by corpus row. Sixteen original control queries reproduced all 160 reference IDs in order. [Source query file](https://huggingface.co/datasets/CohereLabs/beir-embed-english-v3/blob/f018922a46a51388348a307ec2fef28019a33026/msmarco/queries/dev.parquet)

Run the sampler with `disjoint_million.py select DATA --parquet PATH`. Run `disjoint_million.py truth DATA` under four-thread worker headroom, then copy its `truth.npy` and `result.json` into DATA as `truth.npy` and `reference.json`. The `search DATA --chip CHIP --arm PRECISION` command reads the fixed settings from the earlier matched-recall receipt. Depths 128 and 256 were chosen before computing the new reference neighbors.

## Experimental MaxSim refinement on Metal

A prototype decodes eight packed coordinates at a time inside the existing FP16 MaxSim matrix-multiply reranker. It reads only rows belonging to candidate documents. Packed10 uses one scale per row, grouped9 uses one per 16 coordinates, and the experimental grouped12 uses one per 32. On M4 Pro and M5, the compiled 1,024-dimensional kernels reported zero spill bytes at both query tile widths, 16 and 32. The fused scores and ranked IDs matched the FP16 reranker run on fully reconstructed packed rows for each precision, including queries spanning multiple tiles.

For the 11,938 LegalBench-RAG document vectors, the FP16 refinement arrays occupied 24,449,024 bytes. Grouped9 used 15,280,640 bytes (37.5% smaller), packed10 used 15,304,516 bytes, and grouped12 used 19,100,800 bytes (21.9% smaller). These figures cover refinement payloads. The probe kept reference arrays in memory to check correctness.

Four-thread headroom runs searched 735 passages and 60 whole contracts. Each precision used a fixed rerank depth selected on the 568 LegalBench questions. For passage search, FP16 R47, grouped9 R69 and grouped12 R66 recovered exactly 5,678 of 5,680 exhaustive FP32 neighbors. For contract search, FP16 R30, grouped9 R38 and grouped12 R30 recovered 5,675. The tested packed10 depths yielded no exact match to either target. At the original depths R64 and R32, all four formats returned an answer-overlapping passage in the top ten for 521 of 568 questions and an answer-bearing contract for 564.

| Collection | Mac | FP16 batch-16 latency | Grouped9 batch-16 latency |
| --- | --- | ---: | ---: |
| Passages | M4 Pro | 1.256 ms | 1.373 ms |
| Passages | M5 | 1.755 ms | 1.933 ms |
| Contracts | M4 Pro | 3.091 ms | 3.616 ms |
| Contracts | M5 | 4.270 ms | 5.022 ms |

Using the passage depths unchanged on the independent NanoSciFact collection, grouped9 and grouped12 recovered 500 of 500 exhaustive top-ten neighbors on both Macs. FP16 recovered 499. Each found a labeled relevant document first for 33 of 50 questions and in the top ten for 44.

FP16 is the default MaxSim refinement format. Grouped9 offers the largest measured payload reduction at matched LegalBench recall, with higher batch latency. Run `scratch/vpack_public_cpu_audit/metal_packed_maxsim.py` with the FastPplx embedding archive, adding `--scifact` for the independent collection. [Paired timings, depth sweeps, retrieval quality and spill counts](../../docs/benchmarks/vpack_maxsim_packed_refinement.json)

## Public grouped9 MaxSim

The v3 writer accepts `rerank_precision="grouped9"` for multi-vector `pq4d_c16` indexes. Pass `doc_offsets` when building, then call `search_maxsim` on the reopened index. Both inline and external refinement support append, filtered search and negative query tokens.

For 735 LegalBench passages, the complete memory-mapped index and sidecar used 16,873,916 bytes with grouped9 and 26,042,108 bytes with FP16, a 35.2% reduction on disk. Each format recovered 5,678 of 5,680 exhaustive top-ten neighbors on CPU and Metal. For the same vectors grouped into 60 contracts, the two file sizes were 16,863,152 and 26,031,344 bytes, and both formats recovered 5,675 neighbors. Passage depths were 47 for FP16 and 69 for grouped9. Contract depths were 30 and 38, respectively.

Each cell gives **FP16 / grouped9 latency in milliseconds** for one complete search call with eight query tokens per query. Batch 16 returns results for all sixteen queries. The worker requested four threads and headroom. In this revision, the native CPU pool could still select all performance cores. The CPU measurements in the next section verify the effective four-thread limit. Times are medians across eight paired rounds with reversing order.

| Mac | Collection | Metal single | Metal batch 16 | CPU single | CPU batch 16 |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 Pro | Passages | 0.33 / 0.34 | 1.24 / 1.35 | 0.39 / 0.66 | 5.02 / 6.14 |
| M4 Pro | Contracts | 2.17 / 2.15 | 3.09 / 3.63 | 2.32 / 4.80 | 29.04 / 36.72 |
| M5 | Passages | 0.29 / 0.30 | 1.75 / 1.92 | 0.36 / 0.61 | 5.10 / 6.19 |
| M5 | Contracts | 1.75 / 1.80 | 4.29 / 5.03 | 2.37 / 4.21 | 33.90 / 40.58 |

Metal decodes eight coordinates at a time inside the candidate scoring kernel. Both Macs compiled all 32 dimension and query-tile combinations with zero reported spill bytes. CPU decodes documents shared across a batch once, in bounded row tiles. The native decoder produced bit-identical FP16 rows to the materialized reference across all positive finite binary16 scales in the test. The compiled NEON loops on both Macs and the GCC 12.2 AVX2/F16C loop on the Linux droplet each had zero stack accesses. The x86 loop uses 256-bit arithmetic and writes eight FP16 results with a 128-bit store. [Public search timings, file sizes and compiled loops](../../docs/benchmarks/vpack_grouped9_maxsim_public.json)

## Grouped9 CPU tile size and native thread limits

The native decoder now expands up to 4 MiB of FP16 rows per tile, compared with 1 MiB previously. Larger tiles let the scorer cover more shortlisted documents per call and keep more long documents within one tile. The portable NumPy path retains the 1 MiB output limit because it also expands intermediate bit planes. Each tile releases its FP16 buffer before the next allocation. The disk format and rerank depths are identical in both runs.

Both Macs swept 2, 4 and 8 MiB on the first sixteen eight-token LegalBench queries. The 4 MiB candidate then ran eight paired rounds against the previous release on a different set of sixteen eight-token queries. The speedup columns compare grouped9 against its previous release on this second set. The latency columns come from separate FP16 and grouped9 searches at matched recall using the original sixteen queries. Each latency pair gives **FP16 / grouped9** milliseconds per complete call. The compiled CPU runtime reported four native workers on both Macs, and all timings used headroom.

| Mac | Collection | Single-query speedup | Batch-16 speedup | Single-query ms | Batch-16 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 Pro | Passages | 1.17× | 1.09× | 0.42 / 0.62 | 5.88 / 7.01 |
| M4 Pro | Contracts | 1.27× | 1.16× | 2.96 / 4.18 | 41.33 / 45.45 |
| M5 | Passages | 1.12× | 1.09× | 0.61 / 0.87 | 8.62 / 9.98 |
| M5 | Contracts | 1.33× | 1.15× | 3.37 / 4.73 | 45.14 / 51.15 |

With four threads, both formats recovered 5,678 of 5,680 exhaustive passage neighbors and 5,675 contract neighbors on each Mac. The tile change preserved all ranked IDs across all 568 questions on each collection and all passage score bits. On each Mac, 533 of 5,680 contract scores changed by at most 0.00000144. Peak Python-traced allocations for a passage batch grew from 3.08 to 5.11 MiB and a contract batch grew from 3.53 to 5.03 MiB. These allocation figures exclude native library scratch space.

The same release comparison on the four-vCPU Linux AVX2 container improved single-query / batch-16 passage searches by 1.17× / 1.09× and contract searches by 1.37× / 1.16×. In a Linux ARM64 VM on M4 Pro, the previous release used NumPy to decode shortlisted rows. The candidate used NEON and improved passage searches by 2.38× / 1.73× and contract searches by 3.68× / 1.40×. Peak traced allocations for a passage batch in the VM fell from 6.32 to 5.11 MiB. Both Linux runs preserved every ranked ID. The compiled ARM64 decoder loop had zero direct stack accesses. Linux enables this kernel when the process has the vector FP16 capability in its auxiliary vector. [Kernel capability reference](https://docs.kernel.org/arch/arm64/elf_hwcaps.html) · [Measurements and assembly](../../docs/benchmarks/vpack_grouped9_cpu_tiles.json)

To reproduce, save `packages/fast-shared/src/fast_shared/_vpack_grouped9.py` from commit `eb08af3f` to a temporary Python file. Under `fast-worker run --profile bench --cpu-cores 4 --cpu-threads 4 --quiesce headroom`, run `scratch/vpack_public_cpu_audit/grouped9_tile_probe.py ARCHIVE --baseline REFERENCE.py`. Add `--confirm-mib 4` for the second query set and all-question agreement checks. The probe verifies the effective native thread count before timing.
