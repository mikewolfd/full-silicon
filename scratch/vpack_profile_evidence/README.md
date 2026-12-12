# Choosing a vpack profile

Use `vpack_profile()` for ordinary dense lookup. Choose a different profile when a missed neighbor, a delayed response or a larger index matters more to your application. The [API guide](../../docs/benchmarks/vpack_profiles.md) explains how to build and query each index.

## A local assistant benefits from a longer shortlist

At 100K passages the fastest CPU choice that recovered 99% of reference neighbors reranked 48 candidates. Reranking 128 instead cost about 46 microseconds per search on each chip in the calibration run. It avoided 60 incomplete result sets per thousand on separate queries. That is why `local_rag` uses 128. Keep 48 for sustained bulk lookup when throughput matters most. A reference neighbor is a passage in the exhaustive vector top ten. These tests do not measure factual answers, extraction quality or citations.

| Use | Candidates | Calibration median µs, M4 Pro / M5 | Held-out recall@10 | Queries missing any of ten, out of 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Fastest local qualifier | 48 | 217 / 195 | 99.16% | 69 |
| General | 64 | 223 / 206 | 99.58% | 35 |
| Local assistant | 128 | 263 / 241 | 99.91% | 9 |
| High precision | 384 | 397 / 357 | 99.98% | 2 |

Calibration timing used a verified, reopened v3 file. Held-out recall used the application profile and a fresh in-memory build. Both machines gave the same recall in the table. General returned identical ordered IDs at batch sizes 1, 2, 4, 8 and 16. These are separate measurements. The timing difference is an estimate from the original sweep.

## Other scenarios

- **Interactive search and offline distribution.** For a small index or a strict latency budget, the M5 interactive binary preset recovered 98.29% on the separate queries. The M4 Pro PQ4D preset recovered 98.73%. Offline binary search traded recall for size, reaching 97.70% and 96.48% on M4 Pro and M5. For a visible search box with room for a few extra microseconds, general is a stronger starting point.
- **Search within an allowed set.** For repeated searches within 10K of 100K passages, use [filtered_fast](../vpack_filter_guard/README.md) with the real allow list. Both machines matched full grouped9 refinement on fresh random and clustered cases. The masked path recovered the first ten eligible leaders on a 321-way tie, while the old subset method returned different IDs at the same depth. Keep full refinement if missing a candidate is costly. The mask is mandatory for both profiles.
- **Million-passage search.** For one request at a time, routing through 80 of 128 lists and reranking 128 candidates returned 99.24% on the separate queries. For batches, especially on M5, consider `large_low_memory`. Its 1.412 GB grouped9 full scan reached 99.76%, compared with 99.54% for 96 lists and 256 candidates in the 2.205 GB routed index. The [paired comparison](../vpack_ivf_profile/README.md) isolates the newer native IVF implementation. This branch retains its original IVF path. Native timing does not describe that path. The two paths returned the same ordered IDs, but a cutoff equal to a previous score can change a decision after rounding. No flips occurred at the seven fixed cutoffs.
- **Many queries about long documents.** For 2WikiMQA-like work with batches already available, the existing opt-in MaxSim arguments `prune_mode="siftmax", siftmax_t_sigma=2` delivered 1.65× / 1.56× throughput at batch 16 on M4 Pro / M5. Measured ranking quality against human labels stayed the same. Avoid waiting for a batch on interactive requests. Single queries got slower on both chips, and on NanoSciFact the shortlist depended on batch width. Use [unpruned MaxSim](../vpack_siftmax_profile/README.md) when rankings must be repeatable.
- **Agent memory, vocabulary and hybrid lookup.** Packed10 R64 recovered 99.57% on a fresh memory index. The original append check separately covered four additions of 250 rows. Vocabulary acceptance still needs real terms and hard negatives. The hybrid preset uses a BM25 weight of 0.25 and R256. FiQA test nDCG@10 was 0.5550 on 52 judged queries. The development advantage over R128 was about 0.00025 on 35 queries, too small to establish a general preference.
- **Metal bulk search.** E8Q R192 at batch 256 reached about 20.1K / 16.5K queries per second in calibration at 99% recall. For existing grouped9 indexes the [stable selector](../vpack_stable_topk/report.md) won all 80 paired rounds at widths 8–15 across both chips. Batch 16 was near parity. These are different experiments. Neither justifies delaying an individual request to fill a batch.

## Evidence and limits

[verify.py](verify.py) checks four-thread headroom receipts and zero swap growth. It uses integer comparisons for reported recall. With S slots and a target a/b, hits H meet the target exactly when bH ≥ aS. At 99.9% this permits five misses among 5,680 neighbors, but none among 500. A single swapped neighbor can leave judged ranking quality unchanged. Conversely, a good aggregate can hide individual losses. Removing the [CPU scoring pass](../vpack_r128/report.md) lost a neighbor on five queries and gained one on three among 10,000, so we retained it.

The compressed [original sweep](calibration.json.gz) contains 351 candidate rows per chip from 22 jobs. Their worker bundles lacked Git and source identifiers. The verifier reconstructs the original choices for historical analysis only. New profile reports require consistent source versions before pooling. The CPU selector controls below also check the native scan and exact score and ID hashes across widths. The Metal measurements reuse existing paired receipts. Memory estimates compare peak job footprint with 78% of 8, 16, 24, 36 and 48 decimal GB. The original 1M IVF builds first fit at 24 GB. All other calibration jobs fit the 8 GB arithmetic budget. These estimates do not account for concurrent applications.

The [M4 Pro](m4pro-holdout.json) and [M5](m5-holdout.json) checks cover seven static CPU settings. The R48 rows come from the [first M4 Pro](m4pro-r48.json) and [first M5](m5-r48.json) replay. The same separate queries were reused to compare R128, so this is not a second independent validation set. To regenerate the queries, use the `select` function in `scratch/vpack_refinement/disjoint_million.py` at commit `788359eb` on the pinned dev parquet. It excludes calibration texts and vectors before sampling with seed 261212. Place the resulting `queries.npy` beside [holdout.py](holdout.py). Each worker recomputes the 100K reference from normalized vectors using double-precision dot products and a stable sort. Run with the thread limits and worker flags in the API guide, `PYTHONPATH=packages/fast-shared/src:scripts:.` and chip argument `"M4 Pro"` or `M5`. Query arrays stay outside Git.

Run the saved evidence checks from the checkout root with the following command.

```sh
FAST_SILICON_CPU_ONLY=1 PYTHONPATH=packages/fast-shared/src:scripts:. .venv/bin/python scratch/vpack_profile_evidence/verify.py
```
