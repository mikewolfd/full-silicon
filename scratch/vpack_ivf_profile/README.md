# Native IVF replay on 1M passages · fs-u91c

**Keep the dispatch counters. Do not silently replace the old IVF reranker.** The native
path passed speed and p95 gates against old IVF in all 12 primary settings on both chips.
It preserved ordered IDs but changed some legal score cutoff decisions. If exact cutoff
behavior matters, preserve the existing score calculation. Keep native search explicit
while evaluating a separate reranker fix.

- At the 95% floor, native IVF beat both full scans for all three widths on both Macs.
- At 99%, native IVF beat both full scans at B1 on both Macs. The M4 Pro also won at B4
  and B16. The M5 favored full scans for those batches.
- At 99.51%, native IVF beat the qualified grouped9 scan at B1 on both Macs. Full FP16 R64
  fell to **99.43%** held out, disqualifying it at this floor. At B4 and B16, native IVF
  missed the speed gate against grouped9 on both chips.
- Avoid interpolating between widths. At 80 probes, native versus old IVF reached just
  0.67× on M4 Pro and 0.89× on M5 at B2. At B8 it reached 1.30× and 1.27×.

## Recall and scores

Each cell shows calibration / held-out recall@10 as percentages, identical on both chips and
across B1, B4 and B16. P is lists probed out of 128. R is candidate count.

| Floor | IVF P / R | IVF both paths | Full FP16 R64 | grouped9 R | Full grouped9 |
|---|---|---|---|---|---|
| 95% | 24 / 128 | 95.13 / 95.85 | 99.51 / 99.43 | 32 | 97.40 / 97.53 |
| 95% | 28 / 64 | 95.53 / 96.18 | 99.51 / 99.43 | 32 | 97.40 / 97.53 |
| 99% | 80 / 128 | 99.14 / 99.24 | 99.51 / 99.43 | 64 | 99.45 / 99.35 |
| 99.51% | 96 / 256 | 99.69 / 99.54 | 99.51 / 99.43 | 128 | 99.85 / 99.76 |

Both machines produced the same IVF image hashes. Real lists contained 1,000 to 24,622
passages. Preflight block and candidate hashes matched. Old IVF called the dense native scan
once per query. New IVF called one batch scan and one native FP16 reranker per batch. All
ordered IDs matched, including ties. Maximum absolute score error was 2.39e−7 or less,
below 1e−5. No decisions changed at fixed floors of 0.3, 0.5, 0.55, 0.6, 0.7, 0.8 and 0.9.
When each query used its old tenth score as its own inclusive floor, 249, 248, 262 and 265
of 1,000 held-out queries respectively lost that hit. This adversarial check tests whether
any legal floor can distinguish the paths. It does not estimate customer impact.
[One synthetic counterexample](cutoff.json) shows a top hit dropping from 0.9999522567 to
0.9999521971.

## Timings

Each pair is **native IVF throughput ratio / native IVF p95 latency ratio** versus the named
control. A timing pass needs at least 1.05 / at most 1.05 on each chip. P96 comparisons to
FP16 are diagnostic because the control missed the held-out floor.

| P | Batch | M4 Pro old | M4 Pro FP16 | M4 Pro grouped9 | M5 old | M5 FP16 | M5 grouped9 |
|---|---|---|---|---|---|---|---|
| 24 | 1 | 1.107 / 0.92 | 2.780 / 0.43 | 2.724 / 0.43 | 1.082 / 0.94 | 3.851 / 0.34 | 3.871 / 0.34 |
| 24 | 4 | 1.424 / 0.73 | 2.707 / 0.42 | 2.752 / 0.42 | 1.290 / 0.80 | 2.366 / 0.38 | 2.259 / 0.51 |
| 24 | 16 | 1.658 / 0.64 | 2.911 / 0.38 | 2.934 / 0.36 | 1.461 / 0.73 | 2.393 / 0.45 | 2.453 / 0.45 |
| 28 | 1 | 1.072 / 0.94 | 2.854 / 0.41 | 2.803 / 0.42 | 1.053 / 0.96 | 3.713 / 0.35 | 3.707 / 0.35 |
| 28 | 4 | 1.243 / 0.83 | 2.652 / 0.42 | 2.599 / 0.44 | 1.194 / 0.85 | 2.089 / 0.54 | 2.082 / 0.55 |
| 28 | 16 | 1.449 / 0.74 | 2.751 / 0.38 | 2.741 / 0.39 | 1.318 / 0.79 | 2.223 / 0.48 | 2.258 / 0.48 |
| 80 | 1 | 1.080 / 0.92 | 1.280 / 0.83 | 1.350 / 0.80 | 1.051 / 0.96 | 1.485 / 0.75 | 1.499 / 0.74 |
| 80 | 4 | 1.249 / 0.80 | 1.148 / 0.92 | 1.171 / 0.72 | 1.271 / 0.81 | 0.867 / 1.21 | 0.886 / 1.14 |
| 80 | 16 | 1.347 / 0.76 | 1.147 / 0.90 | 1.156 / 0.91 | 1.288 / 0.81 | 0.834 / 1.21 | 0.875 / 1.13 |
| 96 | 1 | 1.111 / 0.90 | 1.014 / 1.01 | 1.099 / 0.96 | 1.073 / 0.95 | 1.192 / 0.90 | 1.218 / 0.89 |
| 96 | 4 | 1.382 / 0.74 | 0.946 / 1.08 | 0.996 / 1.04 | 1.351 / 0.75 | 0.724 / 1.40 | 0.780 / 1.26 |
| 96 | 16 | 1.432 / 0.70 | 0.914 / 1.11 | 0.950 / 1.07 | 1.377 / 0.75 | 0.701 / 1.43 | 0.741 / 1.40 |

## Resources

[Local M4 Pro results](M4Pro.json) and [local M5 results](M5.json) include each round,
p50 and p95 by pair, traces, split-specific checks, startup costs, build times and worker
receipts. All four jobs finished with nominal thermals and zero swap growth. The M4 Pro
had two other contenders at serving admission. These CPU headroom results carry no
Row-61 certification.

| Chip | IVF build seconds | Peak build resident GB | Peak serving resident GB | Build / serve worker peak MiB |
|---|---|---|---|---|
| M4 Pro | 12.24 | 16.93 | 5.08 | 14,630 / 443 |
| M5 | 10.68 | 17.40 | 5.08 | 13,480 / 433 |

Both builds fit 24, 36 and 48 GB at 78%. The combined serving workload also fits 8 and
16 GB. Resident memory includes mapped pages. The worker's physical footprint accounts
for file-backed memory differently. The indexes occupy 2.205 GB for IVF, 2.180 GB for full
FP16 and 1.412 GB for grouped9.

## Design

Compare the inverted file (IVF) search from `7f8ee51d` against only the IVF module from
`ea31dc38`. Both run against the same read-only memory-mapped index on each Mac. The launcher
adapts one unused writer import to its earlier location. This isolates the search change from
training differences and keeps the shared CPU kernels fixed. Train 128 lists on the first 100K
passages and append 100K at a time. The controls scan every PQ4D code and rerank with FP16
at depth 64 or grouped9 at the depth in the table. Both controls use the same full-index codes.

Settings come from `large_tune`, `large_ivf` and `large_scan`. Freeze the two 95% candidates
and one candidate for each higher floor before replay. Check recall@10 separately on 1,000
calibration and 1,000 disjoint MS MARCO Cohere queries using exact neighbors. Report floor
comparisons only when both arms qualify on both splits. Floors allow different measured recall.

- Before timing, count real wrapper returns, require a native library or function, and compare
  hashes of the ordered block IDs handed to the two paths for each preflight batch. Repeat
  correctness checks on uneven lists with 19 identical nearest vectors. Measure numerical
  differences and inclusive score cutoffs separately. Even a one-unit rounding difference
  changes some legal cutoff, since setting the cutoff to the higher score accepts just that score.
- Time four CPU threads with headroom. Pair warm public calls in three ABBA rounds and three
  BAAB rounds using the package peer harness. Each arm processes the same 32 held-out queries
  twice per round. Six rounds use 192 distinct queries. Report median paired queries/second
  ratios and pooled p95 batch latency ratios. B16 has 24 calls per arm per pair, so treat the
  tail estimate cautiously. B2 and B8 are spot checks at 80 probes only. The B16 quality replay
  ends with eight queries. All timed batches are full.
- Measure each build in a fresh process. Measure serving under a separate worker job holding
  all three indexes. Report first calls separately, in old, native, FP16 and grouped9 order.
  The native call shares already touched pages with the old call. These are setup observations,
  unsuitable for cold speed comparisons. Report memory fit using the larger of process resident
  peak including mapped pages and worker physical footprint at 78% of decimal GB. Fit by
  capacity does not guarantee live headroom.

## Reproduction

Run from a checkout of `7f8ee51d` containing this scratch directory with `ea31dc38` available
in Git. Each Mac needs the verified 1M and 100K fixtures used by `bench_vpack_profiles.cohere`.
Stage the disjoint `queries.npy`, `truth.npy` and `reference.json` generated by
`scratch/vpack_refinement/disjoint_million.py` from the main checkout under
`scratch/vpack_ivf_profile/disjoint_inputs/`. Keep fixture data out of Git.

```sh
d=scratch/vpack_ivf_profile
key=$(.venv/bin/python -c 'import uuid; print(uuid.uuid4())')
.venv/bin/python "$d/submit.py" build "$key"
# After both build receipts show success, on the same two hosts
.venv/bin/python "$d/submit.py" serve "$key"
# Once the serve jobs finish, run once per chip with its two IDs
.venv/bin/python "$d/collect.py" "$build_job" "$serve_job"
```

Each build stores about 5.8 GB of temporary images under a private directory named
`fs-u91c-<key>`. A successful serving job removes its images. Retry a failed serving job
with the same key and the affected chip as the last argument. The optional `check` phase
uses a small synthetic fixture to demonstrate a concrete cutoff difference.
