# fs-8c16 • CPU SiftMax at two sigma

**Keep SiftMax opt-in.** It misses the 99.9% recall target on NanoSciFact on both Macs. Batching changes which results survive. Neither judged dataset lost any nDCG@10 in these samples, but neither meets all the gates at every batch size.

| Corpus | B1, B2 recall | B4, B8, B16 recall | Changed rankings at B1 → B4 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| NanoSciFact, 50 queries | 499/500 (99.80%) | 497/500 (99.40%) | 1 → 3 | 0.76074 |
| 2WikiMQA, 300 queries | 2,999/3,000 (99.967%) | 2,999/3,000 (99.967%) | 2 → 2 | 0.95881 |
| LegalBench calibration, 568 queries | 5,676/5,680 (99.930%) | 5,672/5,680 (99.859%) | 8 → 12 | — |

NanoSciFact query 9 swaps document 1304 for 1379 at rank ten even with full-depth stock FP16. Grouped9 at R64 or deeper gets every top-ten ID right there. At B4 and above SiftMax misses two additional short-query neighbors. Stock rankings stay unchanged across batch sizes. The native [SiftMax implementation](../../packages/fast-shared/src/fast_shared/cpu_kernels.py#L14150) splits documents when there are fewer queries than workers. With four or more queries it splits queries instead. Each document partition maintains its own cutoff, while scanning a whole query uses one cutoff. A finite-sigma estimate can fall below one cutoff and above another. That explains why batch-independent recall cannot be assumed.

## Paired throughput

Entries give SiftMax speed relative to the fastest qualifying stock search for that corpus at B1 / B2 / B4 / B8 / B16. Values over one favor SiftMax. These are first-run medians.

| Corpus and control | M4 Pro | M5 |
| --- | --- | --- |
| NanoSciFact grouped9 R64 | 0.95 / 0.97 / 1.07 / 1.18 / 1.00 | 0.92 / 0.91 / 1.00 / 1.09 / 0.99 |
| 2WikiMQA FP16 R64 | 0.68 / 0.72 / 1.34 / 1.44 / 1.65 | 0.65 / 0.72 / 1.29 / 1.36 / 1.56 |
| LegalBench FP16 R64 | 0.79 / 0.90 / 1.05 / 1.10 / 1.04 | 0.85 / 0.88 / 1.04 / 1.04 / 1.15 |

Only the 2WikiMQA batches of four and up cleared both speed gates on both chips while retaining recall. At B16 p95 fell by 34% on M4 Pro and 31% on M5. At B1 p95 rose by 55% and 58% respectively. The earlier LegalBench screen used FP16 R128. R64 already clears 99.9% there and reverses the apparent single-query win. No production default changes follow from this probe.

[First M4 Pro run](m4pro.json) and [first M5 run](m5.json) include stock grids, query lengths, ABBA ratios and dispatch counts. The first comparison counted stock differences against B1 SiftMax, labeled `changed_vs_sift_b1`. The [M4 Pro repeat](m4pro-repeat.json) and [M5 repeat](m5-repeat.json) record same-width comparisons and every changed ranking by batch. The repeats reproduced all 15 SiftMax ranking hashes per chip with zero swap growth. NanoSciFact queries 5 and 37 account for the additional batch misses. On 2WikiMQA the B16 speed ratios were 1.59× and 1.55× in the repeats. Public CPU calls admitted all requested batch widths. SiftMax dispatched one native call per full batch. Stock dispatched one fast scan per query. Six sparse, dense and underfilled mask or ID probes per corpus returned no forbidden IDs.

Worker peak / end footprint was 1,523 / 1,523 MiB on M4 Pro and 1,481 / 1,169 MiB on M5. Both jobs reported zero swap growth and nominal thermal state. Headroom always sets `valid_row61=false` by design. Both measured peaks fit 78% of 8, 16, 24, 36 and 48 GB decimal for these fixtures. That comparison estimates capacity only. SiftMax tables added 156 bytes per vector over the loaded FP16 index, about 7.2% before accounting for stock fast-scan blocks. First use took 16–70 ms including table creation. Temporary allocations and allocator retention can be larger than the tables, with a 46 MB process footprint increase on LegalBench in these runs. We did not isolate the two arms in separate processes.

## Reproduce

Use revision `7f8ee51d`, both configured workers and the public PPLX archive from `scratch/math_e1_maxsim_cap/extract_m5_embs.py`. From the repository root on M4 Pro, with the Hugging Face subsets cached locally, run the following. The first command that stages data prints a temporary path. Set `stage` to that path and supply the job IDs from the submission in printed order.

```sh
dir=scratch/vpack_siftmax_profile
PYTHONPATH=packages/fast-shared/src FAST_SILICON_CPU_ONLY=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python "$dir/stage.py" scratch/math_e1_maxsim_cap/emb_cache_pplx.npz
sh "$dir/run.sh" "$stage"
.venv/bin/fast-worker wait "$m5_job" "$m4_job"
.venv/bin/python "$dir/collect.py" "$m5_job" "$m4_job"
.venv/bin/python "$dir/clean.py" "$stage"
```

See [protocol](protocol.md) for the frozen decision rule and [check.py](check.py) for the public-call benchmark. The worker gives timed CPU jobs four threads under headroom. The quality grid mirrors `bench_vpack_profiles.precision` and uses its FP64 normalization. For each query phrase we take the maximum dot product over each document's vectors, sum phrase scores and use a stable descending sort. Recall counts common IDs out of ten. A changed ranking includes reordering. The evidence lists every changed SiftMax ranking as [oracle, returned] using zero-based indices.

The holdouts share the embedding model with LegalBench. We used the extractor's sorted corpus and query IDs and checked that recomputing all phrase boundaries from the local queries reproduced both offset arrays. All 56 NanoSciFact and 300 2WikiMQA positive labels are binary. We score normalized discounted cumulative gain (nDCG@10) against those labels. This measures retrieved evidence only. LegalBench is a calibration set with no chunk judgments used here.

Within each batch width we sample only equal-length queries for public calls, excluding array assembly. NanoSciFact has at most 14 queries with the same phrase count, so B16 timings cycle examples within a phrase count. Quality includes every query exactly once, with shorter final batches as needed. Five paired rounds alternate ABBA and BAAB. Speed is the median ratio of stock elapsed time to SiftMax elapsed time across rounds. Tail latency is the ratio of pooled call p95 values in the opposite direction. Repeated calls improve timing stability but add no new judgments. When a control misses recall at every depth, we time the lowest-miss choice for diagnostics only.
