# Batched RefSpec resource search

Use `CompactRetrievalSemanticIndex.search_rids_batch` on an open handle when the queries are already available. Keep isolated requests on `search_rids`. Unfiltered, refined dense PQ4D searches share a scan across up to 16 rows. Filtered queries and other formats use the scalar method because their search semantics differ or their raw scores can round differently at a cutoff.

## Search throughput

These medians cover 128 MS MARCO Cohere queries, from embeddings to ranked IDs. They exclude embedding generation and queue delay. Both methods used the same mapped 1,024-dimensional PQ4D pack with grouped9 refinement, sequential IDs, R128 and a minimum cosine of −1.0. The public methods returned identical IDs in order and identical scores. They recovered 1,279 of 1,280 exhaustive top-ten neighbors at 20K and 1,277 at 100K.

| Device | Passages | Serial ms | Batch ms | Paired gain | Stress gain | Reopen gain |
|---|---:|---:|---:|---:|---:|---:|
| M5 CPU | 20,000 | 20.66 | 6.06 | 3.40× | 2.54× | 1.60× |
| M5 CPU | 100,000 | 38.10 | 13.97 | 2.73× | 2.23× | 1.19× |
| M4 Pro CPU | 20,000 | 27.61 | 8.30 | 3.38× | 2.47× | 1.55× |
| M4 Pro CPU | 100,000 | 42.92 | 18.07 | 2.38× | 1.89× | 1.20× |
| M5 Metal | 20,000 | 34.76 | 5.17 | 6.70× | 5.01× | 2.18× |
| M5 Metal | 100,000 | 59.28 | 15.05 | 3.94× | 2.64× | 1.37× |
| M4 Pro Metal | 20,000 | 44.99 | 5.39 | 8.23× | 6.85× | 2.84× |
| M4 Pro Metal | 100,000 | 63.84 | 13.96 | 4.62× | 3.63× | 1.42× |
| Linux x86-64 | 20,000 | 298.31 | 90.33 | 3.33× | 3.22× | 1.61× |
| Linux x86-64 | 100,000 | 469.14 | 157.84 | 3.00× | 3.02× | 1.20× |

Each gain is the median of paired ratios. The two time columns show separate medians. The resident trials used eight pairs in alternating ABBA and BAAB order. The stress trial used 43 inputs with repeats, invalid rows and a partial group. The reopen trial included opening, authenticating and closing the pack once per 128 queries over four pairs with a warm file cache. All runs used four threads and headroom. The first Linux job recorded 0.75 MiB of host swap growth. The table uses the repeat with no net growth. [Worker results and raw timings](result.json)

These paired runs measured the unfiltered batch implementation before the RefSpec compatibility update. The follow-up added optional filters and per-call rerank depth. Filtered searches reuse the eligibility map across the batch and score one query at a time to preserve cutoff behavior.

A [repeat after the compatibility update](compatibility.json) at `efffd96c` confirmed identical rankings and scores. At 100K, median paired throughput gains were 2.16× on M5 CPU, 2.61× on M4 Pro CPU, 3.95× on M5 Metal.

At the standard top 40 and 0.55 cutoff on 100K, all 1,000 serial and batched result lists and scores matched within each backend on M4 Pro CPU, M5 CPU and M5 Metal. The cutoff left 604 queries empty on each. Across all 1,000 queries, the top ten contained 2,138 exact neighbors on CPU and 2,139 on Metal out of 10,000. With a minimum of −1.0 each recovered 9,981. [Default request measurements](threshold.json)

## Calibrating the cutoff

FiQA evaluates relevance judged by people. For each model, we selected the highest minimum cosine that preserved the best development nDCG@10, a ranking measure that gives more credit for relevant passages near the top. We tested −1 and 0 through 1 in steps of 0.05 on 36 development questions and evaluated the selected value on 56 separate questions. We averaged scores over questions with a judged relevant passage in the index. BGE used 20K passages and the other models used 50K. Compare settings within a row.

| Model | Evaluable | No floor | Default 0.55 | Selected floor | Selected nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BGE-small | 36 | 0.4878 | 0.4878 | 0.65 | 0.4878 |
| EmbeddingGemma 2 | 52 | 0.3362 | 0.3362 | 0.75 | 0.3176 |
| FastPplx | 52 | 0.5519 | 0.4110 | 0.25 | 0.5519 |

Keep 0.55 for compatibility. The selected threshold hurt EmbeddingGemma 2 on unseen questions. FastPplx lost 11 of 56 queries to empty results at 0.55. For nearest-neighbor recall use −1.0. A service that needs to withhold weak matches should evaluate false positives on unanswerable questions as well. [FiQA measurements and label hashes](cutoff.json)

## Reproduction

Run each probe separately from the repository root under the four-thread benchmark worker with headroom, with the repository and fast-shared sources on the Python path. Each writes `result.json` in its working directory. Collect that artifact before the next run.

- [probe.py](probe.py) and [defaults.py](defaults.py) accept `--data` pointing at the 100K Cohere fixture with corpus, queries and exact IDs. Add `--metal` for GPU search. The smaller prefix uses fresh exhaustive dot products accumulated in FP64.
- Prepare a label map using the [FiQA instructions](../vpack_relevance/README.md). Pass its path to [cutoff.py](cutoff.py) on a machine with the three matching embedding caches.

## Distinct resource coverage

A document can point to several resources, share an ID with another document, or have no ID. Taking ten documents then removing duplicate IDs left valid results out. The bridge now doubles the document count only for rows that still need results and have a full page above or at the score floor. It stops at the floor, exhausted candidates, or enough distinct IDs. Identity layouts keep the single pass. Very repetitive mappings can require extra scans and a deeper rerank.

The table shows eligible top-ten hits across 64 queries for each of v2 flat FP16 and v3 PQ4D with FP16 refinement. Both formats gave the same counts. These are controlled mappings on the first 128 MS MARCO Cohere passages. They measure coverage under stress, not the frequency of duplicate IDs in deployed packs.

| Mapping | Original | Updated | Independent reference |
|---|---:|---:|---:|
| Four documents per ID | 431 | 640 | 640 |
| Four documents per ID, odd IDs allowed | 387 | 640 | 640 |
| Every fourth document unmapped | 471 | 640 | 640 |
| One ID per document | 640 | 640 | 640 |

The reference ranks normalized vectors in double precision, then expands and filters IDs independently. Refinement covered all 128 documents, with a cosine floor of −1. This isolates mapping errors from approximate candidate selection. The one-to-one results stayed in order. On a second query sample, all 1,264 added hits across the two formats belonged in the reference top ten. Among 64 randomly selected additions, 63 had the same rank. Half-precision rounding reversed two scores about 0.00000165 apart in positions nine and ten. No disallowed ID appeared.

Use [distinct.py](distinct.py) with the cache directory containing `corpus.npy` and `queries.npy`. First point `PYTHONPATH` at the `packages/fast-shared/src` tree from `eafd5646` and run with `--save baseline.json`. Switch to the candidate source and run with `--compare baseline.json`. The query seeds are 20261212 and 732519. Seed 40937 samples the additions.
