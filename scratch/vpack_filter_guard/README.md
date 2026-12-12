# Masked PQ4D for mid-sized filters

Use the explicit `filtered_fast` profile when searching a mid-sized subset repeatedly. It reranks 256 candidates with grouped9 and prefers native masked scoring. Existing callers keep their original routing. The masked path chooses different IDs from the old subset scorer on an adversarial tie, so switching every caller would change behavior.

## Public profile check

After the scratch experiment, [public.py](public.py) compared the new profile directly to the existing full-refinement profile on fresh 128-query random and 128-query clustered slices. Each search allowed 10K of 100K passages. Both Macs returned identical ordered IDs and scores to full refinement in all 20 ordinary cases, with 1,280/1,280 random and 1,277/1,280 clustered neighbors recovered. The new profile also picked the first ten eligible IDs among the 321 tied leaders. The native scan requires a supported CPU library. The portable fallback keeps subset scoring.

The [M4 Pro](public-M4.json.gz) and [M5](public-M5.json.gz) receipts include the six paired rounds and untimed first-block dispatch. Random-mask throughput improved 2.77× and 2.41× at batch one and 6.91× and 6.54× at batch 16, respectively. Repeated masks and widths reuse the same queries. These estimates concern warm calls only. To reproduce this phase run `sh scratch/vpack_filter_guard/run.sh public.py public 15` from the current branch and use the collector below.

## R256 replication

The [independent follow-up](replication.md) matched the ordered results and scores of the prior R256 search and full grouped9 reranking on all 20 ordinary 10K slices on both chips. Eligible FP64 recall was 1,276/1,280 with the random filter and 1,279/1,280 with the clustered filter. The 321-way cutoff tie still changed IDs versus stock R256 in every tested input form and width. The native and full paths recovered 160/160 ordered-reference slots on 16 repeated probes versus 32/160 for the old shortlist. A policy that deliberately uses ascending IDs for tie resolution would have to state this behavior explicitly.

| Chip | Batch | Full grouped9 | Masked R256 | Ratio |
| --- | ---: | ---: | ---: | ---: |
| M4 Pro | 1 | 1.349 ms | 0.493 ms | 2.74× |
| M5 | 1 | 0.970 ms | 0.372 ms | 2.61× |
| M4 Pro | 16 | 19.852 ms | 2.864 ms | 6.93× |
| M5 | 16 | 13.482 ms | 2.046 ms | 6.59× |

These are median times per complete call with a random Boolean mask. Both chips finished all ten jobs combined without swap growth. The largest whole-job worker peak was 2.71 GB. R256 first-use job peaks grew by 0.46% on M4 Pro and 0.26% on M5 compared with full refinement. The worker and end-state readings are included in the receipts.

## What changed

In commit `7f8ee51d`, a CPU query over at most one quarter of the index uses the subset scorer. For PQ4D this unpacks codes and uses NumPy. The scratch change in [guard.py](guard.py) calls the existing masked FastScan instead for grouped9 PQ4D with a native library available. It leaves the installed source intact. Empty and short filters bypass the scan when the rerank budget already covers all eligible rows. NumPy remains the fallback. No GPU, training or external code was used.

## What failed

On the first independent 64-query random filter, masked R128 and the stock R128 scorer agreed. They both missed two neighbors found by full grouped9 reranking on query 50. Eligible FP64 recall was 636/640 versus 638/640. On the clustered filter, query 45 lost one match, giving 636/640 versus 637/640. Both Macs reproduced the same differences. R128 passed the 99% average recall floor but failed the per-query requirement.

A separate test put 321 identical nearest vectors at scattered eligible IDs. The masked path returned the first ten by ascending ID and agreed with full refinement. The prior subset path uses an unstable partial sort at its shortlist boundary and returned a different set of IDs. The masked result improved tie behavior but failed transparent compatibility. This single counterexample rules out an unconditional switch under the current ticket. The [first report](measurements.md) includes all paired times and the case counts.

## Protocol

- Real Cohere MS MARCO, 100K passages, 1,024 dimensions, single-vector grouped9 PQ4D. The reference ranks by normalized double-precision inner product in descending order, then ascending row number. Every output must contain exactly the eligible slots up to ten, with unique allowed IDs, ordered finite scores and padding thereafter.
- NumPy seed 2077 permutes the remaining development queries after excluding all 128 exploratory queries. The first 32 cover cold and edge cases. Positions 32–95 and 96–159 are the R128 random and clustered tests. Positions 160–287 and 288–415 are the R256 replication. Clusters take the nearest corpus rows to the first query of the corresponding clustered slice. The masks do not vary within a batch. Boundary counts use 16 queries per predicate. Only the 10K case was timed as the primary target.
- Random and similarity-clustered allow sets use both a Boolean mask and reversed ID array. Each case checks the public API at B1, 2, 4, 8 and 16. The public call accepted all widths, verified from returned shapes. The existing benchmark trace confirms subset, bitset or direct routing outside timing. The native library resolved to NEON. Internal thread occupancy was not measured.
- R means shortlist depth. The original R128 candidate was frozen after exploratory runs. A separately frozen R256 replication uses fresh queries and masks after R256 matched full refinement on the first slice. The wider R256 and R512 checks within their respective runs are diagnostic only. Compare against both the same depth and the best policy from the prior measured grouped9 profile, full reranking at R10000. Rounding thresholds tested were 0, 0.2, 0.4, 0.55, 0.65, 0.75, 0.8 and 0.95. The validator also compares exact output scores, sufficient for any deterministic score threshold on unchanged results.
- Six paired rounds alternate ABBA with BAAB after untimed correctness checks and warmup. Twelve calls per arm per slice make tail estimates preliminary. Every timed result had to reproduce the corresponding untimed output. The same query block runs on both arms within each round. Repeated formats and widths reuse queries and do not add independent quality samples.
- Require identical ordered results and threshold decisions, no per-query recall loss, no leakage, at least 99% mean recall and at least 1.2× median throughput against both baselines on both Macs. The candidate p95 must be at most 1.05× baseline. Memory compares independent full-job worker peaks against full refinement, allowing 2% growth and zero swap. The 78% decimal budget for 8 GB is 6.24 GB. A job meeting it also fits the 16, 24, 36 and 48 GB arithmetic budgets. This does not establish performance on lower-memory machines.
- Fresh-process first-call costs and end-state physical memory are recorded separately from the warm comparisons. The native path caches 12.8 MB of packed blocks. The reported job footprint includes construction and may reflect unrelated transient buffers. Do not interpret the measured peak difference as the incremental cache size.

## Reproduce

For the original scratch comparison, use the source at `7f8ee51d` with this scratch directory copied in. The experiment substitutes the original guard in memory. Run these commands from the checkout root on the same two-node lab, with the MS MARCO fixture installed on each host. The shell wrapper submits to the CPU benchmark queue with four threads and headroom. Pass the returned job IDs to the collector after completion.

```sh
d=scratch/vpack_filter_guard
sh "$d/run.sh" guard.py full
sh "$d/run.sh" guard.py native
sh "$d/run.sh" run_probe.py paired 65
sh "$d/run.sh" replicate.py replication 28
sh "$d/run.sh" memory256.py native 4
python3 "$d/collect.py" $JOB_IDS
python3 "$d/check_report.py"
```

The compressed JSON files contain per-case checks, per-query misses, first differing IDs, route traces, raw timings and sanitized worker summaries. The independent memory jobs have separate JSON files. The scripts are frozen for reproducibility. The report checker verifies their receipt hashes.
