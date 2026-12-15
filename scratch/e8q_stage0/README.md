# E8Q static retrieval Stage-0 · fs-bloy

Keep the shipped retrieval codecs. The training-free 0.5-bit E8Q prototype improves Metal throughput for batches of 16, reaching 1.31× on 20K passages and 1.49× on 250K. Its single-query advantage ranges from 1.07× to 1.31×, and batches of four miss the 1.25× gate at both sizes. Both E8Q encodings lost the CPU comparison. The shared FP16 rerank store leaves too little room for a twofold size saving against PQ.

## Measured comparisons

Numbers are median ratios of E8Q queries per second divided by peer queries per second. Each timed pair used four CPU threads and fast-worker headroom on M4 Pro. The benchmark selected the first tested candidate count that reached a common 99% exact top-10 recall floor. The table includes each arm’s observed recall. FiQA uses EmbeddingGemma-2 at 512 dimensions. MS MARCO uses existing Cohere passage and disjoint development-query embeddings at 1,024 dimensions.

| Passages | E8Q / peer | Actual recall | Candidates | Q=1 | Q=4 | Q=16 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 20K FiQA | 0.5-bit / PQ, CPU | 99.14% / 99.77% | 256 / 128 | 0.48× | 0.65× | 0.36× |
| 20K FiQA | 0.5-bit / binary-int8, CPU | 99.14% / 99.30% | 256 / 1,024 | 0.52× | 0.32× | 0.19× |
| 20K FiQA | 0.5-bit / PQ, Metal | 99.14% / 99.77% | 256 / 128 | 1.07× | 1.13× | 1.31× |
| 20K FiQA | 1-bit / PQ, CPU | 99.45% / 99.77% | 64 / 128 | 0.56× | 0.53× | 0.26× |
| 250K MS MARCO | 0.5-bit / PQ, CPU | 99.30% / 99.69% | 256 / 64 | 0.20× | 0.15× | 0.12× |
| 250K MS MARCO | 0.5-bit / binary-int8, CPU | 99.30% / 99.38% | 256 / 256 | 0.22× | 0.10× | 0.10× |
| 250K MS MARCO | 0.5-bit / PQ, Metal | 99.22% / 99.69% | 256 / 64 | 1.31× | 1.18× | 1.49× |

At 512 dimensions the 0.5-bit scan representation costs 36 bytes per vector, including FP16 scale and bias. PQ costs 68 and binary-int8 costs 578. Including the 1,024-byte FP16 rerank vector makes the totals 1,060, 1,092 and 1,602 bytes. At 1,024 dimensions the totals are 2,116, 2,180 and 3,202 bytes. These counts cover per-vector persisted arrays and exclude index headers, small codebooks and implementation workspaces. The 1-bit code costs the same per vector as PQ.

Both prototypes reached the higher 99.8% LegalBench-RAG recall floor on 3,915 passages, along with the 99% NanoSciFact floor on 18,012 passages, using held-out queries and both named models. Across those four fixtures, 0.5-bit CPU throughput was 0.17–1.18× PQ, with 2–4× as many candidates. The 1-bit CPU prototype matched PQ's candidate count on all four and reached 0.16–0.78× PQ throughput. The narrower 0.5-bit code on Metal reuses the shipped nibble scanner, candidate selector and FP16 refinement. Both experimental CPU implementations materialize a score array and select candidates with NumPy before calling the production native FP16 reranker. The results apply to these implementations.

## Method and scope

C4 constructs the balanced sixteen-code support/sign block and C8 constructs the 256-code support/sign codebook. Both select a code independently for each eight-dimensional group after the production centering and signed Hadamard rotation. The CPU scans quantize per-query lookup tables to bytes, tile four queries together and use NEON table instructions. Neither codebook needs an offline training step. The December 8 ticket revision limits GPU lookup to C4 and removes the prefix-cache arm. [E8Q paper, sections 5.1 and 5.2](https://arxiv.org/html/2612.06162v2)

For each fixture, the benchmark scores normalized queries against stored FP16 passage vectors in float32 to obtain exact top-10 neighbors. Candidate depths follow a geometric grid. Each measurement includes query preparation, first-stage scoring, selection and reranking. Timing uses three alternating ABBA/BAAB pairs on warmed indexes. The FiQA and MS MARCO runs use 128 held-out queries for calibration and the first 64 for timings. The CPU score checks compare the NEON result with a float-LUT reconstruction and its rounding bound. The Metal score check compares with that independent reconstruction on four queries and 64 documents.

The full named LegalBench and NanoSciFact caches contain fewer than 100K distinct passage rows per fixture. We measured their actual sizes and used FiQA and MS MARCO for the endpoint checks. The failures at 20K and 250K rule out the ticket’s across-size promotion gate. These runs establish exact-neighbor recall, not end-user relevance labels. A separate fixed-depth comparison includes symmetric int8, binary-int8, GW 1-bit and E8-2b on both named datasets. [Quality controls](reference_quality.json)

## Reproduction

Run the scripts from the repository root with its Python environment and both the root and fast-shared sources on PYTHONPATH. Set OMP_NUM_THREADS and VECLIB_MAXIMUM_THREADS to 4, and submit timed commands with the fast-worker bench profile, four cores and headroom. Select the CPU queue and cpu_compute class for CPU runs. The CPU drivers compile their small C++ scan library in a temporary directory. The commands below use environment variables for the existing fixture directories.

```sh
probe=scratch/e8q_stage0
python "$probe/screen.py" "$LEGAL_SCIENCE_CACHE" c4.json
python "$probe/c8.py" "$LEGAL_SCIENCE_CACHE" c8.json --fiqa "$FIQA_CACHE"
python "$probe/references.py" "$LEGAL_SCIENCE_CACHE" controls.json
python "$probe/capacity.py" "$FIQA_CACHE/eg2/corpus.npy" "$FIQA_CACHE/eg2/queries.npy" 20000 fiqa_eg2 fiqa_cpu.json
python "$probe/metal.py" "$FIQA_CACHE/eg2" fiqa_metal.json --n 20000
python "$probe/capacity.py" "$COHERE_1M/corpus.npy" "$COHERE_DEV/queries.npy" 250000 msmarco_cohere cohere_cpu.json --peer binary_int8
python "$probe/metal.py" "$COHERE_1M" cohere_metal.json --n 250000 --queries "$COHERE_DEV/queries.npy"
```

Each result JSON retains the recall curve and all paired timing measurements. The worker receipts show zero swap growth for every measured job. [Worker receipt summary](workers.json)
