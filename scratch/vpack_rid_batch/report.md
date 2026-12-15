# Batched RefSpec resource search

Use `CompactRetrievalSemanticIndex.search_rids_batch` on an open handle when the queries are already available. Keep isolated requests on `search_rids`. Refined dense PQ4D searches can share a scan across up to 16 rows. With `use_metal=False`, this includes dense CPU filters with more than 4,096 eligible documents covering over a quarter of the corpus, and filters where packed refinement scores every eligible document. Other filtered searches keep the scalar path to preserve cutoff behavior.

## Unfiltered search after ca46506f

For CPU search on 100K passages, the largest throughput gains came from batches of 4 to 15 already available queries. Sixteen still had the best absolute throughput among the sizes measured. An isolated query can use the same open handle without waiting for other queries.

The table measures warm public calls on MS MARCO Cohere embeddings with PQ4D, grouped9, explicit resource IDs starting at one, R128, top ten and a cosine floor of −1. Single-query times are averages over serial calls. For batches, times are amortized per query. Each time column uses its own median. A gain is the median of eight paired ratios, so dividing two displayed times can give a slightly different value.

| CPU index | Queries per call | M5 before → after (µs/query) | Gain | M4 Pro before → after (µs/query) | Gain |
|---|---:|---:|---:|---:|---:|
| 100K | 1 | 266.0 → 253.4 | 1.04× | 331.8 → 293.1 | 1.13× |
| 100K | 4 | 174.1 → 142.3 | 1.22× | 226.7 → 173.3 | 1.31× |
| 100K | 5 | 173.6 → 159.1 | 1.09× | 221.0 → 192.8 | 1.15× |
| 100K | 8 | 159.2 → 130.5 | 1.22× | 201.8 → 158.0 | 1.28× |
| 100K | 12 | 164.1 → 132.5 | 1.24× | 197.4 → 154.5 | 1.28× |
| 100K | 15 | 165.7 → 118.4 | 1.40× | 193.5 → 135.5 | 1.44× |
| 100K | 16 | 116.0 → 109.7 | 1.06× | 133.6 → 124.8 | 1.06× |
| 1M | 1 | 1771.1 → 1751.1 | 1.01× | 1380.0 → 1359.8 | 1.02× |
| 1M | 4 | 1052.6 → 822.5 | 1.28× | 1288.7 → 982.8 | 1.31× |
| 1M | 8 | 877.8 → 852.2 | 1.03× | 1021.2 → 981.7 | 1.02× |
| 1M | 16 | 840.1 → 832.5 | 1.01× | 906.4 → 901.0 | 1.00× |

At the default top 40 and 0.55 cutoff, four-query batches on 100K gained 1.21× on M5 and 1.32× on M4 Pro. The same batch size also improved for identity IDs and FP16 reranking. The 100K Metal results changed little. At 16 queries the paired ratios were 1.04× on M5 and 1.00× on M4 Pro. The M4 Pro identity-ID Metal control at top ten and batch 16 measured 0.97×. The GPU kernels did not change.

The 1M four-query speedup varied. On M5, a repeat measured 1.03× versus 1.28× above. The new implementation stayed near 825 µs per query, while the parent varied from 851 to 1,053 µs. M4 Pro showed similar variability during development. Plan around the smaller gains at this size.

### What changed

- On Apple Silicon, balanced short batches can split by query, avoiding partial result merges. A five-query trial on four M5 cores slowed down with that approach. The implementation keeps the split by document when more than one query slot would go unused or the packed codes exceed 16 MiB. This conservative size limit separates the 100K and 1M cases tested here. The exact crossover between those sizes remains unmeasured.
- When scanning by document, workers can now merge and rescore separate shortlists in parallel. A trial streaming the full 1M codes on each worker slowed eight-query M4 Pro batches to 0.89× the parent. The size limit avoids this case.
- A single packed shortlist of 128 × 1,024 can use multiple Apple CPU cores. The query rotation computes the squared norm term once. Packed refinement gathers the winners before filling any required padding.
- On open, the bridge recognizes identity layouts and proves when explicit IDs strictly increase with one ID per document. Those lookups skip overfetching and deduplication. Other mappings retain the general path for aliases and holes.

The timings exclude opening the file, building the index and generating embeddings. Explicit layouts now require up to two additional linear comparisons at open. No open-time gain is claimed. The tests compare IDs, order and scores against the prior implementation on the same pack. They do not calibrate a new recall target or compare with FAISS.

### Verification and reproduction

Both Macs used four threads and headroom. The benchmark alternated ABBA and BAAB and checked results after every timed call. Seed 30013 selected 128 queries from 1,000 for 100K and the first 64 of those for 1M. Each run used a single index. The 1M run used Metal for the build and CPU for the timed searches. The Metal controls at 100K preceded the final CPU-only query rotation change. [Timings and worker receipts](unfiltered.json)

The independent sample excluded those 128 queries. It checked 9,045 result lists including repeated IDs, forbidden aliases, ties, invalid queries and exact score cutoffs. Each matched the parent, with zero disallowed IDs. The M4 Pro NEON one-query and four-query scan loops had identical disassembly after normalizing addresses. No additional register spills appeared in those loops.

To reproduce, extract the baseline next to [unfiltered.py](unfiltered.py) in a disposable checkout and include the extracted package in the worker bundle.

```sh
base=scratch/vpack_rid_batch/old_shared
mkdir "$base"
git archive ca46506f:packages/fast-shared/src/fast_shared | tar -xf - -C "$base"
```

Run `python scratch/vpack_rid_batch/unfiltered.py` under the benchmark worker with the repository and fast-shared sources on the Python path. Use separate jobs with `--metal` for 100K Metal or `--million` for 1M CPU. Collect each job's `result.json`. Run `--audit` separately for the held-out comparison.

## Filtered and repeated resource IDs

On 100K MS MARCO Cohere passages, admitting half the resource IDs reduced a single CPU search to about 0.72 ms on both Macs. The one-ID-per-document case can use the allowed slots directly as document positions. Eligible CPU filters share a scan across up to 16 queries. When documents share an ID or lack a mapping, the bridge can read a wider prefix of an already ranked shortlist before repeating the search. It preserves the previous sequence of rerank depths.

| CPU workload | M5 before → after (ms) | Gain | M4 Pro before → after (ms) | Gain |
|---|---:|---:|---:|---:|
| Single, half eligible | 3.07 → 0.72 | 4.28× | 3.59 → 0.72 | 5.03× |
| Batch, half eligible | 33.75 → 11.02 | 3.06× | 32.93 → 9.70 | 3.34× |
| Batch, half eligible, FP16 | 33.06 → 12.33 | 2.67× | 31.80 → 11.29 | 2.83× |
| Batch, 64 eligible | 3.19 → 1.08 | 2.93× | 3.93 → 1.20 | 3.28× |
| Batch, every fourth document mapped | 38.50 → 10.97 | 3.51× | 33.32 → 9.37 | 3.53× |
| Batch, 128 shared IDs | 13.73 → 9.73 | 1.40× | 12.50 → 8.95 | 1.41× |
| Batch, 128 shared IDs, half eligible | 47.65 → 10.99 | 4.38× | 45.99 → 9.56 | 4.82× |
| Batch, ordinary unfiltered control | 9.80 → 9.87 | 0.99× | 9.26 → 9.16 | 1.02× |

The single row reports the median time for 16 serial calls divided by 16. Each batch row measures all 64 queries. The two times are separate medians and each gain is the median of eight paired ratios in alternating ABBA and BAAB order. All optimized rows won eight of eight pairs on both Macs. The ordinary control showed little change. Both workers used four threads and headroom and reported zero swap growth.

The baseline is `c1d6b867`. Both implementations read the same open PQ4D pack with 1,024 dimensions, grouped9 unless marked FP16, CPU requested explicitly, R128, top ten and a −1 cosine floor. The embeddings are real. We assigned synthetic resource IDs starting at one, allowed odd IDs for the half filter and used a repeating cycle of 128 IDs for the sharing stress case. Every timed result matched the baseline in ID, order and score. [Worker measurements, including identity layouts](filtered.json)

The [additional parity check](parity.py) used 64 disjoint queries (seed 4828), 8,800 documents truncated to 128 dimensions, tied vectors, a shared forbidden alias, zero and NaN queries, and cutoffs including a returned score. All 9,045 result lists across grouped9, packed10 and FP16 matched the parent with no forbidden IDs. This checks consistency with the previous search. It does not measure recall against exhaustive search.

To reproduce the timing comparison, save the baseline with `git show c1d6b867:packages/fast-shared/src/fast_shared/refspec_bridge.py > parent_bridge.txt`. Include that file in the worker bundle and pass it to [filtered.py](filtered.py) on a worker with the 100K Cohere fixture. Run parity.py with the same argument and source paths. Both scripts check the source hash before loading it.

## Unfiltered search throughput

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

These paired runs measured the unfiltered batch implementation before the RefSpec compatibility update. The follow-up added optional filters and per-call rerank depth. That version reused the eligibility map across the batch and scored filtered queries one at a time.

A [repeat after the compatibility update](compatibility.json) at `efffd96c` confirmed identical rankings and scores. At 100K, median paired throughput gains were 2.16× on M5 CPU, 2.61× on M4 Pro CPU, 3.95× on M5 Metal.

At the standard top 40 and 0.55 cutoff on 100K, all 1,000 serial and batched result lists and scores matched within each backend on M4 Pro CPU, M5 CPU and M5 Metal. The cutoff left 604 queries empty on each. Across all 1,000 queries, the top ten contained 2,138 exact neighbors on CPU and 2,139 on Metal out of 10,000. With a minimum of −1.0 each recovered 9,981. [Default request measurements](threshold.json)

## Calibrating the cutoff

FiQA evaluates relevance judged by people. For each model, we selected the highest minimum cosine that preserved the best development nDCG@10, a ranking measure that gives more credit for relevant passages near the top. We tested −1 and 0 through 1 in steps of 0.05 on 36 development questions and evaluated the selected value on 56 separate questions. We averaged scores over questions with a judged relevant passage in the index. BGE used 20K passages and the other models used 50K. Compare settings within a row.

| Model | Evaluable | No floor | Default 0.55 | Selected floor | Selected nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BGE-small | 36 | 0.4878 | 0.4878 | 0.65 | 0.4878 |
| EmbeddingGemma 2 | 52 | 0.3362 | 0.3362 | 0.75 | 0.3176 |
| FastPplx | 52 | 0.5519 | 0.4110 | 0.25 | 0.5519 |

### Choosing an opt-in floor

For FastPplx searches that prioritize surfacing a relevant passage, pass `min_cosine=0.25` to `search_rids` or `search_rids_batch`. Keep the 0.55 default when returning weak matches is costly. At 0.45 the results fall between those two choices. We chose this intermediate setting by taking the highest floor that preserved at least 95% of the best development nDCG@10. The rule was exploratory and the 95% goal did not quite hold on the test questions.

| FastPplx floor | Test nDCG@10 | Questions with a judged hit | Empty lists | Nonempty after withholding known answers |
|---|---:|---:|---:|---:|
| 0.55 (default) | 0.4110 | 31/52 | 11/56 | 29/52 |
| 0.45 | 0.5222 | 39/52 | 6/56 | 44/52 |
| 0.25 | 0.5519 | 42/52 | 0/56 | 52/52 |

For the last column we excluded all known relevant passages for each question before candidate selection. Unjudged passages may also answer the question, so this is a measure of willingness to return a result, not a false-positive rate. At 0.25 the search returned all 560 slots, the same as no floor. The lower threshold gave no gain over 0.55 for BGE-small or EmbeddingGemma 2. Both Macs produced identical metrics using four CPU threads and headroom. [FiQA measurements and label hashes](cutoff.json)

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
