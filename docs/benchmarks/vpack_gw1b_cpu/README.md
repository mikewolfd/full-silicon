# Single-query GW1B CPU search

GW1B scores a 1-bit query by counting the sign differences between the query and each passage, then looking up a cosine for that count. The table depends only on the embedding dimension. The previous native kernel evaluated 1,025 cosines and allocated the table for every 1,024-dimensional search. Commit `5ec3c416` reuses one table per caller thread and checks the operating system’s thread limit only when a dense search reaches the existing parallel threshold.

## Results

Median single-query latency, in microseconds. The paired count shows how many of the eight rounds improved after the native change.

| Passages | M4 Pro before → after | M4 Pro pairs | M5 before → after | M5 pairs | Recall@10 on both variants |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64.47 → 60.64 | 8/8 | 72.01 → 67.65 | 7/8 | 98.52% |
| 4,096 | 90.82 → 88.40 | 6/8 | 116.78 → 111.81 | 7/8 | 96.48% |
| 100,000 | 161.66 → 158.92 | 7/8 | 294.90 → 305.25 | 5/8 | 95.86% |

The table reuse saves roughly four microseconds on the 512-passage index on both Macs. Its share of total latency shrinks as the native scan covers more passages. The 100K M5 trial provides no consistent speed gain. The earlier M5 trial before the NumPy query-packing optimization also produced exactly the same IDs and score bytes on all three indexes.

The raw paired medians, result digests, recall counts and worker receipts are in [m4_pro.json](m4_pro.json), [m5.json](m5.json), and [m5_before_packbits.json](m5_before_packbits.json).

## Method

Each run enters `CompressedVPackIndex.search_dense` once per query, including query normalization and rotation, 1-bit GW1B scoring, candidate selection, and native FP16 reranking. Every variant uses the same index, searches for ten passages and reranks 64 candidates. Both timed variants use the production facade and query packing optimization from `e444ba61`. The receipts include its SHA-256 and the SHA-256 of both native kernel sources.

The input is the first 512, 4,096, or 100,000 MS MARCO passages from the pinned Cohere Embed English v3 fixture and the same 128 real development queries. Each four-thread headroom run warms both libraries, times eight pairs with alternating order, and records the median latency of each 128-query block. Each pair must return identical top-ten IDs and FP32 scores for every query. The measured queries start after index construction and library compilation.

Use the matching dataset cache and run these commands inside a four-core `fast-worker --profile bench --quiesce headroom` job. Set the BLAS thread limits to four as well. The benchmark swaps the two compiled retrieval libraries in the process cache so both kernels run against the same in-memory index.

```sh
git show 2f496c3b:packages/fast-shared/src/fast_shared/cpu_kernels.py > baseline_cpu_kernels.py
PYTHONPATH=packages/fast-shared/src python scratch/vpack_gw1b_cpu/bench.py baseline_cpu_kernels.py
```

## CPU dispatch and coverage

Apple Silicon and Linux ARM64 select `neon` automatically when the CPU advertises dot-product instructions. An explicit `neon_i8mm` request also requires I8MM support. GW1B uses the same NEON population-count kernel in both libraries. x86-64 dispatch checks CPU features and operating-system vector register support before selecting among SSE4.2, AVX2, AVX-VNNI, AVX-512BW, AVX-512VNNI, and AVX-512VNNI with vector population count. A portable C++ implementation and a NumPy implementation are available.

The two connected hardware benchmark workers are Apple Silicon Macs. The local Linux ARM64 guest runs under Apple’s Virtualization Framework. Rosetta exposes SSE4.2 by default and AVX2 with `ROSETTA_ADVERTISE_AVX=1`. The repository’s native Linux x86-64 CI workflow covers published revisions. A subsequent native Linux x86-64 run exercised portable C++, SSE4.2 and AVX2 on the same DigitalOcean virtual machine. AVX2 was selected automatically.

The parity harness runs the dense scorer, dense top-k, single and batched MaxSim scorers, and MaxSim top-k. Two or four concurrent callers cycle through dimensions 128, 384, 512, 1,024 and 2,048. It compares every score and ID against the same backend before the change, including repeated dimension switches.

The M4 Pro and M5 exercised NEON, i8mm, portable C++, and NumPy. Rosetta ran portable C++, SSE4.2, and AVX2. The seven-tier x86 cross-build and the existing GW1B tests passed 60 cases. AVX-VNNI and the AVX-512 variants have compilation coverage in this run. [Architecture receipts](isa_parity.json)

### Linux ARM64 with GCC

Debian GCC 12 advertises IEEE half precision on AArch64 but accepts the C++ storage type `__fp16`. Two conversions in the native retrieval library used `_Float16`. That prevented all three ARM native variants from compiling and made automatic dispatch use NumPy. Commit `82aaa6de` selects the GCC spelling in those conversions. Apple Clang emitted byte-identical assembly for the complete NEON retrieval library before and after this portability fix on each Mac. [Assembly receipts](apple_assembly.json)

The GCC compatibility test applies this two-conversion fix to both versions before testing their native score parity. It also checks the new scores against the original NumPy implementation. The real-passage recovery test compares the prior automatic backend with the repaired automatic backend.

On the M4 Pro’s Linux ARM64 guest, automatic dispatch recovered from NumPy to NEON. With 4,096 real passages and the same 128 queries, median public search latency fell from 488.12 to 171.55 microseconds (2.85×). All eight paired rounds improved. The top ten IDs agreed in all 1,280 positions and the largest absolute score difference was 1.20e-7. Both arms ran in the same Linux guest, with the container limited to four virtual CPUs and the Mac worker reserving four cores under headroom. [Linux recovery receipt](linux_gcc_recovery.json)

### Native Linux x86-64 with AVX2

The GW1B scorer with cached dimension tables returned identical ranked IDs and score bits to the previous scorer. Median single-query latencies across rounds were 844 to 724 µs at 512 passages, 1,557 to 1,564 µs at 4,096, and 3,139 to 3,019 µs at 100K. The corresponding median within-round speed ratios were 1.17×, 1.07× and 1.02×. At 4,096 rows the paired statistic and the two independent medians differ in direction. All three native backends also passed concurrent kernel parity checks across five dimensions and five operations. [Per-round latency and parity](../vpack_linux_x86_avx2_headroom.json)
