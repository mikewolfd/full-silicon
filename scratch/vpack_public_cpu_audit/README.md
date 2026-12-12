# Public vpack CPU and writer comparisons

These probes use the cached Cohere MS MARCO corpus in `$HOME/.cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1`. From the repository root, run `python scratch/vpack_public_cpu_audit/prepare_references.py` to extract the older implementations from their recorded Git revisions before creating a worker bundle. Include the generated `old_packing.py`, `previous.py`, `old_writer.txt` and `prep_baseline.py` in the bundle.

Use the benchmark profile with four cores, four threads and headroom. Set `PYTHONPATH=packages/fast-shared/src:.` and cap BLAS and OpenMP at four threads. The Mac probes write `result.json` to the worker's current directory. The native x86 probes write the files listed below.

| Command under `scratch/vpack_public_cpu_audit/` | Measurement |
| --- | --- |
| `python check.py` | Public PQ4D R64 and previous benchmark helper on 100K passages, with exact ID and score checks at batch sizes 1, 16 and 1,000. |
| `python faiss_matched.py run` | Public PQ4D R64 and FAISS PQ FastScan with FP32 refinement at identical aggregate top-ten recall. FAISS uses the existing peer benchmark environment. |
| `python prep_probe.py` | Compare CPU query preparation and filtered top-k results against the previous public implementation on 4,096 real passages. |
| `python pack_check.py` | Query preparation and bit packing on 4,096 real passages. It checks strided inputs, empty batches, and exact search outputs before reporting paired timing. |
| `python write_probe.py` | V3 writer bytes, elapsed time and temporary allocations for FP16 and packed10, inline and external. Allocation tracing and uninstrumented timing use separate passes. |
| `python x86_dispatch.py` | Time portable C++, SSE4.2 and AVX2 on identical public indexes in all six backend orders. Writes `x86-dispatch.json`. |
| `python x86_query_chunks.py` | Search 1,000 queries in chunks of 32 through 1,000 with AVX2. Writes `chunks.json`. |

## Public CPU search and writer results

At batch 1,000 on the 100K-passage corpus, the public CPU search recovered 9,951 of 10,000 reference neighbors. Median throughput across five rounds was 5,941 queries/s for vpack and 5,373 for FAISS. The median of the five within-round speed ratios was 1.090×. Batch size matters when applying this result to interactive requests. [Public CPU and FAISS receipts](../../docs/benchmarks/vpack_public_cpu_headroom.json)

On M4 Pro, the same 100K-passage comparison produced 9,938 queries/s for vpack and 9,315 for FAISS at 99.51% recall. Vpack won all five paired rounds on each Mac. The median within-round M4 Pro ratio was 1.067×. [Per-round results](../../docs/benchmarks/vpack_public_cpu_headroom.json)

On M5, writing the 100K × 1,024 index with inline FP16 refinement took a median 130.1 ms, down from 170.3 ms. Temporary allocations during the write fell from 221.3 MiB to 2.4 MiB. Inline packed10 writes fell from 181.5 to 146.2 ms and from 148.2 to 2.4 MiB. The probes compared the entire output file by SHA-256 and reopened it. Timing and allocation tracing ran in separate passes. [V3 writer receipts](../../docs/benchmarks/vpack_writer_memory_headroom.json)

On M4 Pro the inline FP16 write fell from 135.5 to 111.2 ms, and inline packed10 fell from 169.0 to 145.2 ms. Temporary allocations fell to 2.4 MiB for both formats on both Macs. [Writer results](../../docs/benchmarks/vpack_writer_memory_headroom.json)

## Native x86-64 CPU search

Automatic dispatch selected AVX2 on the eight-vCPU DigitalOcean machine. The worker used four threads under headroom. Each backend searched the same index. The table gives median call latency across six balanced run orders, in milliseconds. Single-query and batch-16 tests used the same 96 queries. The batch of 1,000 used the full held-out query set.

| Codec | Queries per call | Portable C++ | SSE4.2 | AVX2 |
| --- | ---: | ---: | ---: | ---: |
| `pq4d_c16` | 1 | 10.68 | 4.35 | 3.10 |
| `pq4d_c16` | 16 | 171.45 | 42.16 | 25.02 |
| `pq4d_c16` | 1,000 | 6,694.16 | 1,000.26 | 438.54 |
| `gw1b_fwht` | 1 | 7.05 | 3.18 | 2.92 |
| `gw1b_fwht` | 16 | 136.46 | 30.63 | 26.53 |

All three backends returned identical ranked IDs at all tested shapes. AVX2 changed FP32 score rounding by up to 1.26e-6. The host exposes SSE4.2, AVX2 and F16C. Execution on AVX-VNNI and AVX-512 hardware remains unmeasured here. [Native Linux receipts](../../docs/benchmarks/vpack_linux_x86_avx2_headroom.json)

At 99.51% aggregate recall, PQ4D R64 reached 2,533 queries/s and FAISS PQ FastScan with refinement reached 2,937 queries/s in batches of 1,000. FAISS led in all five paired rounds. The median vpack/FAISS ratio was 0.867×. Both engines searched the same 100K passages and 1,000 queries as the two Mac runs. FAISS mixed two batches at depth 55 and five at depth 56 to match vpack's aggregate top-ten recall exactly. [Corrected build and timing rounds](../../docs/benchmarks/vpack_linux_x86_avx2_headroom.json)

Splitting the same 1,000 queries into smaller public calls reduced throughput on this VM. The median was 2,369 queries/s in one call, 1,602 at 256 queries per call, 1,182 at 128, 831 at 64 and 956 at 32. All chunk sizes returned the same 10,000 ranked IDs and FP32 score bits. These five rotating-order rounds measured vpack alone. [Chunk sweep](../../docs/benchmarks/vpack_linux_x86_avx2_headroom.json)

## AVX2 register use

On the native Linux droplet the revised four-query PQ4D lookup loop had zero stack accesses in the GCC and Clang builds. The original GCC loop had ten per iteration. In the final GCC comparison, the median 1,000-query call took 410.9 ms before and 383.9 ms after. The median within-round throughput ratio was 1.074×, with all ten rounds faster. Both builds returned all 10,000 ranked IDs and score bits identically.

At 99.51% matched top-ten recall, the committed AVX2 path reached 2,619 queries/s and FAISS reached 2,752 queries/s. The median within-round vpack/FAISS ratio was 0.926×. These runs used 100K real passages, four threads, warmed indexes and headroom. [Worker and assembly receipts](../../docs/benchmarks/vpack_linux_avx2_registers.json)

The original profile put 381 ms of a 433 ms batch in the native scan and selection call, 20 ms in rotation and 11 ms in FP16 reranking. Sampling one in 128 block operations within the native loop attributed 72% of sampled time to table lookup and accumulation, and 28% to converting scores and selecting candidates.

| GCC experiment | Stack accesses per lookup-loop iteration | Median throughput relative to original |
| --- | ---: | ---: |
| Packed totals with compiler-managed temporaries | 9 | 1.092× |
| Two queries per scan | 0 | 0.950× |
| One code byte per step | 3 | 0.939× |
| Four queries, two explicit lookup temporaries | 0 | 1.113× |
| Hand-assigned registers for the whole loop | 0 | 1.087× |

Each exploratory variant ran ten paired rounds with identical outputs. The release uses four queries and two explicit lookup temporaries. It accounts for carries between adjacent byte sums in registers, then restores document order before candidate selection. The compiled loop check is part of the Linux x86 CI build for GCC and Clang. Run it on the native worker with `python scripts/check_pq4d_x86_spills.py`, or pass `--library` to inspect an already-built ELF library. [Loop check](../../scripts/check_pq4d_x86_spills.py)

## AVX2 candidate selection and compact reranking

On the eight-vCPU Linux droplet, four worker threads searched 100K Cohere passages in batches of 1,000 under headroom. PQ4D checked whether each passage could still enter the top 64 before calculating its floating-point score. The release comparison against the previous spill-free lookup recovered the same 10,000 ranked IDs and FP32 score bits. The median paired throughput ratio was 1.096×, with 9 of ten rounds faster.

At 99.51% matched aggregate top-ten recall, vpack reached 3,237 queries/s and FAISS reached 3,429 queries/s. The median within-round vpack/FAISS throughput ratio was 0.932×, with vpack ahead in 0 of five rounds. Across the five rounds, median average latency per 1,000-query batch was 308.9 ms for vpack and 291.6 ms for FAISS. GCC and Clang produced zero direct stack accesses in the inspected lookup loop and the entire sparse scoring function, including the heap update. Run the Linux CI check with `python scripts/check_pq4d_x86_spills.py --include-selection` on an AVX2/FMA machine. Independent parity checks covered 56 cases including short final blocks, tied scores, missing scales, subnormal scales, nonfinite inputs and filtered searches.

| Compact refinement at R128 | Refinement storage per passage | Recall@10 | AVX2 scoring throughput vs. portable C++ | Release whole-search throughput vs. previous compact path |
| --- | ---: | ---: | ---: | ---: |
| packed10 | 1,282 bytes | 99.80% | 1.291× | 1.029× |
| grouped9 | 1,280 bytes | 99.81% | 1.287× | 1.074× |

The compact comparisons held the PQ4D scan fixed to isolate the reranking change. All 128,000 compact candidate scores matched the portable implementation bit for bit on the fixture. Multiplying the ten-bit significand by the exact power of two for subnormal half-precision scales removed a library call. Each format also matched the old scorer across all 1,024 nonnegative subnormal-or-zero bit patterns and the smallest normal scale. The compact rows use their own measured recall. [Search rounds, native checks and index settings](../../docs/benchmarks/vpack_linux_avx2_selection.json)

## CPU preparation for filtered searches

Only the symmetric one-bit GW1B scorer needs packed query signs and the square root of the centered query norm. Other CPU scorers can use the rotated query and score constant directly. In the 128-query, 1,024-dimensional case this removes a 128 KiB sign mask and a 16 KiB packed output from each affected preparation call.

These public filtered searches scored sixteen eligible passages from an index of 4,096 Cohere passages, with four threads and headroom. At batch 16, median paired throughput relative to the previous code is shown below.

| Codec and query precision | M4 Pro | M5 | Linux AVX2 |
| --- | ---: | ---: | ---: |
| PQ4D | 1.038× | 1.031× | 1.045× |
| GW1B, four-bit query | 1.029× | 1.026× | 1.045× |
| E8 | 1.019× | 1.024× | 0.995× |
| L5 | 1.026× | 1.018× | 1.054× |

All tested batches returned the same ranked IDs and score bits on each machine. The MaxSim score matrices also matched on the grouped-token fixture. The one-bit GW1B control continued to form packed signs. All twelve affected codec/batch combinations ran faster on each Mac. On Linux, ten ran faster. E8 at batch 16 and L5 at batch 128 had lower median throughput. A one-core compile overlapped the last part of the Linux L5 run under headroom. [Filtered preparation receipts and all batch sizes](../../docs/benchmarks/vpack_filtered_cpu_preparation.json)

## AVX2 PQ4D cache tuning

The scan reuses four query lookup tables across a slab of 32-passage blocks. A separate query tile bounds the number of queries whose lookup tables a worker revisits before moving to the next range. The native search swept eleven configurations at 100K passages, 1,024 dimensions, batch 1,000 and R64. Eight passage blocks and 64 queries per tile reached 1.033× baseline throughput in eight screening rounds and 1.034× in twelve fresh confirmation rounds.

In the fixed build, the median paired throughput ratio against the previous vpack was 1.009×, with five of ten rounds faster. At 99.51% aggregate recall it reached 2,689 queries/s against 2,745 for FAISS. The median paired vpack/FAISS ratio was 0.993×.

Vpack retains the existing scan default. At batch 512 the initial six-round improvement of 5.5% reversed to a 2.9% slowdown across twelve new rounds. At batch 1,000 the fixed candidate gained about 1% in both series, winning five of ten and seven of twelve rounds. Ranked IDs and score bits matched throughout. GCC and Clang each passed the full scorer and lookup-loop spill checks. [Cache settings and matched-recall timings](../../docs/benchmarks/vpack_linux_avx2_cache.json)

## Dense Metal query rotation

The dense scorers that consume rotated coordinates now skip sign packing and the square root used by one-bit GW1B. Each 32-lane SIMD group keeps four coordinates per lane during each 128-point transform. The two transforms share their intermediate permutation through threadgroup memory. The spill guard compiled every supported dimension from 128 through 2,048 in increments of 128. It reported zero stack spill bytes per thread for all 16 variants on M4 Pro and M5.

On the CPU-built 100K Cohere PQ4D index, both Metal paths returned identical ranked IDs and score bits at R64 and 99.51% recall. In eight paired four-thread headroom rounds, the median old/new latency ratios for preparing 128 queries were 1.121× on M4 Pro and 1.083× on M5. Complete single-query search reached 1.015× and 1.010× respectively. At batch 16, complete search reached 0.999× and 1.007×. [Measurements and spill counts](../../docs/benchmarks/vpack_metal_dense_query_rotation.json)

## Metal MaxSim query preparation and rerank depth

The one-bit GW1B scorer consumes packed signs, a norm and a scoring constant. At 1,024 dimensions those outputs occupy 136 bytes per query token. The original kernel also emitted 4,096 bytes of rotated coordinates. PQ4D MaxSim now requests only its coordinates and scoring constant. Both preparation kernels reported zero spill bytes at every supported dimension on M4 Pro and M5. Scores and ranked IDs matched the prior implementation bit for bit on each Mac. This includes the sum, mean and max negative-token aggregations.

The fixture groups 12,288 real MS MARCO Cohere passage embeddings into 1,920 ragged documents, with 384 empty documents. Each query groups eight real query embeddings. The recall figures describe retrieval on these synthetic groups. Evaluation of a trained token-level retriever requires its own token embeddings and relevance judgments. The FP32 reference ranks all documents by exact MaxSim. On the first 64 queries, GW1B at R123 and PQ4D at R64 both recovered 637 of 640 neighbors (99.53%). Across eight paired four-thread headroom rounds over those 64 queries, median latency per call was:

| Mac | Queries per call | GW1B R123 | PQ4D R64 | Median paired speedup |
| --- | ---: | ---: | ---: | ---: |
| M4 Pro | 1 | 0.287 ms | 0.340 ms | 1.18× |
| M4 Pro | 16 | 1.104 ms | 2.519 ms | 2.28× |
| M5 | 1 | 0.281 ms | 0.354 ms | 1.26× |
| M5 | 16 | 1.447 ms | 9.354 ms | 6.46× |

With both depths fixed, the next 61 queries recovered 607 of 610 neighbors with GW1B (99.51%) and 608 with PQ4D (99.67%) on each Mac. The GW1B primary file occupied 1,633,472 bytes and PQ4D occupied 1,658,304 bytes. Each used a 25,165,824-byte FP16 rerank sidecar. [Measurements, sizes, per-depth recall and spill counts](../../docs/benchmarks/vpack_metal_maxsim_queries.json)

Run the preparation probe with the prior module as its only argument. Extract it using `git show ac020bfe:packages/fast-shared/src/fast_shared/vpack_compressed.py`. The depth probe uses the current implementation and computes its own FP32 reference.

## PQ4D MaxSim for short queries

For queries of up to eight tokens, each Metal SIMD group scores four document tokens against eight query tokens. A 1,024-dimensional query uses a 128 KiB FP32 lookup table, down from 256 KiB. The scorer reads packed document words directly and keeps each partial score in a register. Both Macs reported zero stack spill bytes for all 48 short-query lookup and scoring variants. Each passed 864 comparisons against the prior scorer, covering ragged and empty documents, scales present and absent, NaNs, aggregation modes, and both single and batched calls.

On LegalBench-RAG tier 2, 568 real questions supplied two through eight FastPplx phrase vectors each. The same 11,938 contextual subchunk vectors formed 735 passages or 60 whole contracts. Every query returned identical ranked IDs and score bits before and after. Against exhaustive FP32 MaxSim, passage search recovered 5,678 of 5,680 top-ten neighbors at R64, and contract search recovered 5,675 at R32. Using the dataset's labeled answer spans, the top ten included an overlapping passage for 521 of 568 questions and an answer-bearing contract for 564. The first result met those criteria for 179 and 530 questions, respectively.

Eight paired rounds measured public search with four threads and headroom. The table gives median latency for a batch of 16 eight-phrase questions. On single eight-phrase questions, passage search reached 1.10× on M4 Pro and 1.17× on M5. Whole-contract search reached 1.07× and 1.15× respectively.

| Mac | Collection | Prior latency | New latency | Paired speedup |
| --- | --- | ---: | ---: | ---: |
| M4 Pro | Passages | 1.603 ms | 1.285 ms | 1.25× |
| M4 Pro | Contracts | 3.528 ms | 3.226 ms | 1.10× |
| M5 | Passages | 2.400 ms | 1.843 ms | 1.30× |
| M5 | Contracts | 5.046 ms | 4.386 ms | 1.15× |

On the earlier grouped Cohere fixture, batch-16 PQ4D fell from 9.366 to 3.388 ms on M5 and 2.516 to 2.061 ms on M4 Pro, preserving 637 of 640 neighbors at R64. Reproduce with the two probe scripts in this directory and the corresponding reference modules from commit `0d328d76`. [Measurements, input digests and spill counts](../../docs/benchmarks/vpack_pq4d_short_maxsim.json)

## Inverted-list routing at 99.51% recall

Each CPU engine searched the same 100,000 real 1,024-dimensional MS MARCO passages. Each timed call returned ten IDs for one query. The four configurations used product quantization with four-bit codes and refinement against stored vectors. Vpack stored FP16 refinement vectors. FAISS 1.16.1 stored FP32 vectors in `IndexRefineFlat`. The routed configurations each trained 128 inverted lists and reranked 128 candidates. The full scans calibrated their rerank depth. All eight timed passes for every configuration recovered exactly 9,951 of 10,000 exhaustive neighbors. Each pass used four threads and headroom with the same shuffled query order within a machine.

Each latency is the median of the eight per-pass median call times, in milliseconds.

| Machine | Vpack full scan | Vpack routed | FAISS full scan | FAISS routed |
| --- | ---: | ---: | ---: | ---: |
| M4 Pro | 0.221 | 0.239 | 0.513 | 0.382 |
| M5 | 0.199 | 0.210 | 0.466 | 0.356 |
| Linux AVX2 | 2.274 | 2.456 | 3.354 | 2.613 |

All three machines matched recall at vpack full-scan R64, 85 probed lists for vpack IVF, and 83 for FAISS IVF. The flat FAISS index used R56 for the first 509 query positions and R55 for the rest. Vpack visited an average of 65,276 passages when probing 85 lists. Probing 79 lists placed only 9,950 reference neighbors in the scanned lists, even assuming perfect ranking. The first probe count whose lists contained 9,951 was 80. The counts describe this corpus and these trained centroids.

The complete Mac index files occupied 219,205,504 bytes for full-scan vpack, 221,189,128 for routed vpack, 422,465,727 for flat FAISS and 424,025,638 for routed FAISS. Vpack's file totals include refinement sidecars. These are persisted sizes.

Freezing the settings and applying them to 1,000 disjoint queries produced the following top-ten hit counts out of 10,000. The reference used exhaustive FP64 dot products and corpus-row tie breaks. Sixteen control queries reproduced all reference IDs in order.

| Machine | Vpack full scan | Vpack routed | FAISS full scan | FAISS routed |
| --- | ---: | ---: | ---: | ---: |
| M4 Pro | 9958 | 9950 | 9964 | 9953 |
| M5 | 9958 | 9950 | 9964 | 9953 |
| Linux AVX2 | 9958 | 9950 | 9964 | 9953 |

Sorting selected list IDs into storage order in the Python caller preserved every output ID and score bit on both Macs. Its median whole-search latency was higher in all eight comparisons, at probe counts 8 and 85 for one query and batches of 16. The index retains its existing list order. The Python fallback for batched IVF searches now honors the first `OMP_NUM_THREADS` value for automatic outer query parallelism, including four-thread fast-worker jobs. [Repeated timings, routing coverage, index sizes and independent-query results](../../docs/benchmarks/vpack_ivf_100k_headroom.json)

To reproduce, use `disjoint_million.py select` to populate a directory with the independent query embeddings. Run `ivf_matched.py --reference DIRECTORY` and place the resulting `truth.npy` in that directory. Run `ivf_matched.py DIRECTORY` with both the repository and fast-shared source on the Python path, using a four-thread headroom worker. The FAISS peer uses the repository peer-benchmark environment in a separate process.

## Contextual passage routing on LegalBench-RAG

On M4 Pro, 568 tier-2 questions searched 735 passages built from 11,938 FastPplx subchunk vectors. Each question used two to eight phrase vectors. The exhaustive FP32 reference summed the best token similarity for each query phrase, then selected the ten highest-scoring passages. The CPU worker used four threads and headroom.

| Lists probed out of 32 | Passage candidates | FP16 rerank depth | Recovered neighbors out of 5,680 | Recall@10 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 256 | 64 | 5,626 | 99.05% |
| 8 | 256 | 128 | 5,626 | 99.05% |
| 8 | 512 | 64 | 5,668 | 99.79% |
| 16 | 512 | 64 | 5,673 | 99.88% |
| 32 | All 735 | 64 | 5,678 | 99.96% |

At eight probes, doubling the candidate pool recovered 42 additional neighbors. Doubling rerank depth at either fixed pool recovered the same neighbors by count. The public retrieval pipeline at eight probes and depth 64 also matched individual native calls on every returned ID and score across the 568 questions. This sweep measured retrieval quality. [All nine settings and input digests](../../docs/benchmarks/vpack_ivf_maxsim_legal_m4pro.json)

Run `ivf_maxsim_legal.py ARCHIVE --output RESULT.json` against the FastPplx tier-2 embedding archive to reproduce the recall sweep.

## FP16 scoring for a fixed MaxSim candidate set

When the filter leaves at most as many eligible passages as the FP16 rerank depth, vpack can score those passages directly. This also applies to a full scan whose entire corpus fits within the rerank budget. On a newly built index this path skips construction of the transposed PQ scan blocks. The native reranker batches queries within a bounded tile. For small token sets it uses individual calls to preserve the accumulator chosen for one query. On macOS, queries with more than eight phrases and an incomplete final group of eight use the previous candidate order to preserve FP32 score rounding.

The sample comprises 32 LegalBench-RAG questions with eight phrase vectors each and the first 192 passages in the embedding cache. The three machines used four cores, four threads and headroom. Every measured before/after search returned the same IDs and FP32 score bits. In all four configurations, the top ten recovered all 320 exhaustive neighbors on each machine.

| Eligible passages | FP16 depth | Queries per call | M4 Pro speedup | M5 speedup | Linux AVX2 speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 64 | 1 | 2.42× | 2.37× | 2.63× |
| 16 | 64 | 16 | 4.62× | 4.78× | 5.01× |
| 64 | 64 | 1 | 2.18× | 2.20× | 2.91× |
| 64 | 64 | 16 | 2.93× | 2.85× | 4.88× |
| 128 | 64 | 1 | 1.01× | 1.02× | 1.04× |
| 128 | 64 | 16 | 1.01× | 1.00× | 1.01× |
| All 192 | 192 | 1 | 2.08× | 2.08× | 3.54× |
| All 192 | 192 | 16 | 3.09× | 2.30× | 5.50× |

Speedups are the median within-round ratios from eight alternating paired passes. At 128 eligible passages and depth 64, both paths used the compressed scan to choose the shortlist. The timings include query preparation, candidate selection and ranking. [Paired timings and reference-neighbor counts](../../docs/benchmarks/vpack_ivf_filtered_maxsim_headroom.json)

Prepare the real fixture with `ivf_filtered_maxsim.py prepare ARCHIVE FIXTURE.npz`. Extract `packages/fast-shared/src/fast_shared/vpack_ivf.py` from commit `efa9181a` as `ivf_reference.txt`. Run `ivf_filtered_maxsim.py compare FIXTURE.npz ivf_reference.txt result.json` using the four-thread benchmark worker.

## Packed eligibility filters at 100K and 1M passages

Each index uses the first 128 coordinates of real Cohere MS MARCO embeddings, rounded to FP16 before building a PQ4D index. Each passage and each query have one vector. All three CPU workers used four threads and headroom. The timing includes filter resolution, FP16 scoring and selection of the top ten. All 32 queries matched the previous ranked IDs and FP32 score bits at both filter sizes. Each configuration recovered 320 of 320 exhaustive neighbors among the eligible passages.

The latency columns are median round times for 32 serial calls divided by 32, in microseconds per query. Speedup uses the median of the eight paired round ratios.

| Machine | Total passages | Prior latency, 16 eligible | Current latency, 16 eligible | Speedup at 16 eligible | Speedup at 128 eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| M4 Pro | 100K | 73.7 | 35.8 | 2.06× | 1.96× |
| M4 Pro | 1M | 336.7 | 49.8 | 6.73× | 6.55× |
| M5 | 100K | 64.4 | 30.8 | 2.10× | 2.02× |
| M5 | 1M | 304.6 | 44.6 | 6.80× | 6.48× |
| Linux AVX2 | 100K | 837.1 | 580.4 | 1.49× | 1.44× |
| Linux AVX2 | 1M | 3962.5 | 708.6 | 5.53× | 5.03× |

Sparse packed filters expand only occupied 64-bit words. For small eligible sets in large FP16-backed indexes, the reranker receives only the selected token boundaries and reads the original FP16 rows in place. Using a list of passage IDs also benefits from the shorter token-boundary check. The result file includes that separate end-to-end control. The dense-filter control also checked 12.5% and 50% eligibility during filter resolution. A separate Metal probe on each Mac compared a Boolean mask and an oversized packed mask on 4,099 two-vector passages. All 80 returned IDs and score bits matched. [Worker settings, paired timings, peak allocations and recall](../../docs/benchmarks/vpack_packed_filter_headroom.json)

To reproduce the CPU comparison, extract `packages/fast-shared/src/fast_shared/vpack_compressed.py` from commit `5efd13a3` and pass that file to `packed_filter.py`. The probe uses the cached 1M passage corpus and 100K benchmark queries by default. Pass `--search-filter ids` for the plain-ID control. Run `packed_filter_metal_check.py` under a GPU worker for the Metal parity check.

## Filtering by a list of passage IDs

MaxSim now skips building a corpus-wide bitmap when it can search a short list of IDs directly. Pruning still gets a bitmap. Larger lists are converted to a membership mask once, which also yields the sorted, deduplicated IDs. Both representations now agree when a caller supplies a single-use iterator.

The comparison against `f602505e` uses the 128-coordinate Cohere inputs above, R128, four threads and headroom. The sparse case searches 1M passages with 16 eligible. The dense case searches 100K passages with 50K eligible. Latency covers the full public query on a warmed index.

| Machine | Sparse prior (µs) | Sparse current (µs) | Sparse speedup | Dense prior (ms) | Dense current (ms) | Dense speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 Pro | 39.6 | 33.1 | 1.19× | 3.989 | 1.369 | 2.83× |
| M5 | 32.3 | 27.0 | 1.20× | 3.256 | 1.239 | 2.63× |
| Linux AVX2 | 740.8 | 618.1 | 1.22× | 33.792 | 9.682 | 3.37× |

Both versions returned identical ranked IDs and score bits on each machine. At 100K and 1M, 32 queries recovered all 320 eligible reference neighbors for lists of 16 and 128 passages. At 100K, eight queries recovered 74/80 neighbors with 12,500 eligible and 69/80 with 50,000 eligible. A separate check of the Metal-enabled API on each Mac matched a Boolean mask for all 160 ranked IDs and score bits across sparse and dense lists. [Paired latency, allocations and recall](../../docs/benchmarks/vpack_id_filter_headroom.json)

To reproduce, extract `vpack_compressed.py` and `retrieval_index.py` from `f602505e`. Run `packed_filter.py vpack_compressed.py --retrieval-baseline retrieval_index.py --search-filter ids` under the benchmark worker. For the dense case, add `--sizes 100000 --query-count 8 --search-counts 12500 50000`.

### PQ4D scan selection experiment

For 12,500 eligible passages out of 100K, the default search gathers and repacks eligible token codes. An experiment used the index's existing packed blocks and passed the eligibility bitmap directly to the native scan. The warmed-index speedups at that filter size were 6.93× on M4 Pro, 6.47× on M5, 8.78× on Linux AVX2. Both scans returned identical ranked IDs and score bits for the eight queries at every tested filter size. Cold packing costs and ragged multi-vector documents remain to be measured before changing scan selection.

To reproduce, use the current `vpack_compressed.py` as the experimental reference, changing the first sparse-branch condition in `_search_maxsim_filtered` to `n_allowed <= 512`. Run the public comparison with `--search-filter packed --sizes 100000 --query-count 8 --search-counts 4096 12500 25000`. The experimental reference is the bitset-scan arm.

## Cold and warm filtered PQ4D MaxSim

For a cold sparse query, search builds a compact token list with array operations and gathers the codes once. If the full packed blocks are already resident, multi-token queries covering at least one eighth of the documents can pass the eligible IDs directly to the native scorer. That reuse path requires at least 128 eligible tokens. Both paths preserve the existing exact rerank shortcut.

Cold here means the first filtered query without cached transposed PQ4D blocks. The native library and source index were already loaded. Warm queries start with the blocks resident. All jobs used four threads and headroom. The prior column uses revision `ba5b9ee5`. Latencies are in milliseconds per query.

| Machine | Layout | Block cache | Eligible | Prior | Integrated | Paired speedup |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| M4 Pro | Single | Cold | 12,500 | 3.763 | 0.539 | 7.12× |
| M4 Pro | Ragged | Warm | 6,250 | 2.240 | 0.343 | 6.56× |
| M4 Pro | Legal | Warm | 48 | 0.309 | 0.295 | 1.04× |
| M5 | Single | Cold | 12,500 | 2.995 | 0.463 | 6.44× |
| M5 | Ragged | Warm | 6,250 | 1.967 | 0.271 | 7.25× |
| M5 | Legal | Warm | 48 | 0.274 | 0.258 | 1.06× |
| Linux AVX2 | Single | Cold | 12,500 | 32.702 | 3.862 | 8.59× |
| Linux AVX2 | Ragged | Warm | 6,250 | 25.298 | 2.877 | 8.71× |
| Linux AVX2 | Legal | Warm | 48 | 4.422 | 3.555 | 1.24× |

The single-vector fixture uses 100K real Cohere embeddings at 128 coordinates. The ragged fixture groups those embeddings into 25K documents, including empty spans, and four embeddings per query. The legal fixture retains the original 1,024-dimensional phrase vectors and passage boundaries. At the tabled settings the searches recovered 40/40, 36/40 and 79/80 exhaustive reference neighbors respectively. Every integrated configuration matched the previous ranked IDs and score bits on all three machines. The four-query LUT6 lookup loop had zero direct stack accesses on both Macs and Linux AVX2. [All shapes, paired timings, temporary allocations and assembly checks](../../docs/benchmarks/vpack_filtered_pq4d_layouts.json)

Extract `vpack_compressed.py` from `ba5b9ee5` and `4f1f0755` into distinct files. Under the four-thread benchmark worker, run `scan_layouts.py prior.py --compact-reference compact.py`. For LegalBench, add `--legal fixture.npz`, using the fixture from `ivf_filtered_maxsim.py prepare`. Run `scan_asm_probe.py` for the ARM64 lookup-loop check and `scripts/check_pq4d_x86_spills.py --include-selection` for Linux AVX2.

## SSE4.2 register use

The GCC 12.2 build of the four-query PQ4D lookup loop read or wrote the stack ten times per inner iteration. Keeping two lookup temporaries and accumulating adjacent byte totals as packed words removed all ten accesses. Clang 14.0.6 already kept its original accumulators in registers. The release uses the packed layout with GCC and the original layout with Clang. Linux CI inspects the compiled SSE4.2 loop under both compilers. The selected binaries matched the executable code of the corresponding benchmark arms byte for byte. Each compiler passed 92 focused carry, score and top-k parity tests.

| Real passage embeddings | Public search at R64 | Packed / original throughput, GCC | Packed / original throughput, Clang | Recall@10 in both arms |
| --- | --- | ---: | ---: | ---: |
| 100K × 128 | Dense batch of 16 | 1.020× | 1.010× | 481/640 |
| 100K × 128 | Filtered four-vector MaxSim | 0.999× | 1.058× | 70/80 |
| 20K × 1,024 | Dense batch of 16 | 1.026× | 0.977× | 638/640 |
| 20K × 1,024 | Filtered four-vector MaxSim | 1.019× | 0.951× | 80/80 |

Each ratio is the median of 30 paired warmed-index timings across three worker jobs on the same Linux x86-64 host, with four threads and headroom. All ranked IDs and FP32 score bits matched. The timings varied across jobs. The GCC change provides a verified spill reduction with a small whole-search effect. The Clang candidate lost throughput on both full-dimensional shapes. [Paired timings, worker receipts and loop disassembly](../../docs/benchmarks/vpack_sse42_lookup.json)

To reproduce the public comparison, build the reference from `9c790479` and the candidate with the same compiler and force the SSE4.2 backend. For the exploratory Clang candidate, enable `FS_PQ4D_SSE_PACKED_ACCUM` in a separate checkout before compiling. Run `sse_lookup.py --prior prior.so --current candidate.so --corpus rows128.npy rows1024.npy --queries queries1024.npy --output result.json` under the four-thread headroom worker. The input digests accompany the timings. To check the release binary, run `python scripts/check_pq4d_x86_spills.py --backend sse42 --library release.so`.

## Memory-mapped index writes

Dense IVF, multi-vector IVF and the compact retrieval index now share a writer that streams contiguous arrays directly into a temporary shard. It converts strided arrays one section at a time. On 20,000 real 1,024-dimensional passage vectors, peak traced allocation for an IVF save with FP16 refinement fell from 39.1 MiB to at most 11.1 KiB. For the compact INT8 index with FP16 refinement it fell from 58.6 MiB to at most 8.4 KiB. These figures cover temporary Python and NumPy allocations during the save. The source index was already resident.

| Public save with FP16 refinement | M4 Pro | M5 | Linux x86-64 |
| --- | ---: | ---: | ---: |
| Dense IVF PQ4D | 1.13× | 1.34× | 1.63× |
| Multi-vector IVF MaxSim | 1.13× | 1.36× | 1.51× |
| Compact INT8 | 1.16× | 1.33× | 1.69× |

The table gives median within-pair write speedups under the four-thread headroom worker, with 12 pairs per Mac and six on Linux. It measures the public save call through shard replacement. Durable flush latency and query latency were outside the timing interval. File hashes, ranked IDs and score bits matched for all six configurations on all three machines, including saves without refinement. M4 Pro disk timings varied substantially, particularly in the initial pilot. [Per-round timings, file sizes, allocation peaks and hashes](../../docs/benchmarks/vpack_mmap_writer_headroom.json)

To reproduce, extract `vpack_ivf.py` and `retrieval_index.py` from `ac7a5598`. Run `mmap_writer.py prior_ivf.py prior_compact.py --corpus corpus.npy` under the four-thread headroom worker using the MS MARCO Cohere fixture.

## Sequential resource IDs

For v3 files with one sequential resource ID per document, the public writers accept `rid_layout="identity"`. The reader checks the sequence and shares its memory-mapped offsets with the resource ID views. Dense documents use the same sequence for reverse lookup. Multi-vector documents can share their first vector offsets unless a document is empty. The RefSpec search API can then return document numbers directly.

| PQ4D fixture | Explicit bytes | Identity bytes | Smaller | M4 Pro CPU | M5 CPU | Linux x86-64 CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100K × 128 dense | 3,201,792 | 2,401,668 | 25.0% | 1.09× | 1.10× | 1.17× |
| 20K × 1,024 dense with FP16 at R64 | 43,845,440 | 43,685,316 | 0.37% | 1.13× | 1.10× | 1.11× |
| 25K documents, 1/2/5/8 vectors | 2,401,888 | 2,201,764 | 8.33% | 1.05× | 1.04× | 1.09× |
| 25K documents, 0/2/5/9 vectors | 2,401,888 | 2,301,856 | 4.16% | 1.02× | 1.01× | 0.98× |

Ratios measure median within-pair search throughput for the public top-40 resource API on real MS MARCO Cohere embeddings. The multi-vector fixtures use synthetic document boundaries. Both Mac CPUs ran 20 alternating pairs and Linux ran ten, with four threads and headroom. Each configuration returned all 1,600 ranked IDs and scores identically across the four fixtures. M5 Metal ratios ranged from 1.02× to 1.03× over ten pairs. M4 Pro Metal passed the same parity check with ratios of 1.02× to 1.05× over ten pairs.

With empty documents, validating the stored reverse map raised the median warm open and close time from roughly 0.10 to 0.13 ms on M5 and from 0.92 to 1.18 ms on Linux. M4 Pro open times varied considerably between runs. [File sizes, paired timings and input digests](../../docs/benchmarks/vpack_identity_rids.json)

Run `rid_layout.py` under the four-thread headroom benchmark worker with the MS MARCO Cohere cache. Add `--metal` for GPU search. The default explicit writer remains compatible with older readers. A compatibility check against `f5ae48df` covered 14 combinations of inline and external FP16, packed10 and grouped9 refinement. The old reader rejected identity files and read the new explicit files.
