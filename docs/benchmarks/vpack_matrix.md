# Validate vpack settings

Use `matrix` to run the Cartesian product of applicable settings. Choose the quick grid for regression checks and a focused real-data grid for a recall decision. Use the existing `validate` command for malformed inputs and other index types, and `abba` for paired performance claims.

## Quick check

From the repository root with a synchronized development environment, run this command once per output file. Each timed run uses four threads and headroom.

```sh
.venv/bin/fast-worker run --profile bench --cpu-cores 4 --cpu-threads 4 --quiesce headroom \
  -e FAST_SILICON_CPU_ONLY=1 -e OMP_NUM_THREADS=4 -e VECLIB_MAXIMUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 \
  -- .venv/bin/python scripts/bench_vpack_peers.py matrix --require-batch-parity \
  --jsonl-out /private/tmp/vpack-cpu.jsonl
```

For Metal, remove `-e FAST_SILICON_CPU_ONLY=1`, add `--metal` after `matrix` and change the output name. A busy GPU can delay timed work. A short untimed correctness check can use the express profile with `--repeats 0`. For distributed jobs, bundle the checkout and request the JSONL file as an artifact.

The quick grid uses 48 documents at 128 dimensions and four queries. It checks 1,156 CPU cases (including `osq_2b`/`osq_4b`) or Metal requests (including Metal IVF and Chimera-UMA `rerank_on_cpu`). The fixture exercises compatibility and ordering. Its recall and timing ranges do not predict production behavior.

## Real embeddings

This example uses a directory containing two float32 NumPy matrices, `corpus.npy` and `queries.npy`. Both must have the same width. Select a prefix with `--n-docs` and `--n-queries`. Real mode uses all rows by default. Choose a narrow grid first to avoid training every codec on a large corpus.

```sh
.venv/bin/fast-worker run --profile bench --cpu-cores 4 --cpu-threads 4 --quiesce headroom \
  -e OMP_NUM_THREADS=4 -e VECLIB_MAXIMUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e FAST_SILICON_CPU_ONLY=1 \
  -- .venv/bin/python scripts/bench_vpack_peers.py matrix \
  --data-dir "$HOME/.cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1" \
  --grid '{"family":["rid"],"codec":["pq4d_c16"],"precision":["grouped9"],"filter":["all"],"depth":[96,128,176],"batch":[1,16]}' \
  --min-recall 0.9951 --require-batch-parity --repeats 3 --jsonl-out /private/tmp/vpack-real.jsonl
```

The six CPU searches reproduced the same ordered IDs on both Macs. Across 1,000 queries, R96 recovered 9,972 of 10,000 exact neighbors, R128 recovered 9,981 and R176 recovered 9,984. The worst single query missed two at R96 and one at each other depth. Add `--max-misses-per-query 1` to reject R96 on that workload.

## Coverage and cost

```sh
.venv/bin/python scripts/bench_vpack_peers.py matrix --full --plan
.venv/bin/python scripts/bench_vpack_peers.py matrix --full --metal --plan
```

The full synthetic presets plan 702,600 CPU cases and 233,448 Metal requests. These counts include CPU instruction sets that can be unavailable on a particular machine. To execute, remove `--plan` and run through the bench worker. Use `--shard 1/8` through `--shard 8/8` with identical arguments and separate outputs to partition by build. Check every shard's summary. The output file is created exclusively to protect earlier receipts.

`--grid` accepts a JSON object or file. Each key replaces an axis with a nonempty list of distinct values. The plan prints every domain. Inactive axes have no effect on that path. For example, specifying L5 encoders alone leaves the other codecs in the plan. Set `codec` and `family` to restrict it. Unknown names, invalid values and overrides with no eligible use fail before building.

| Family | Active settings beyond k, batch and filter |
|---|---|
| `dense` | v3 compression + `osq_2b`/`osq_4b`, refinement, query bits for GW1B, depth, CPU backend and threads, adaptive `rescore_width_z`, Metal `rerank_on_cpu` and eligible Metal L5 split |
| `rid` | Actual v2 or v3 write, digest-checked reopen, resource IDs, floor, depth, v3 layout and optional external refinement |
| `maxsim` | Multi-vector codecs, GW1B bits, negative aggregation and weight, eligible CPU FP16 SiftMax pruning/sigma and adaptive `rescore_width_z` |
| `ivf`, `ivf_maxsim` | CPU PQ4D (including `soar_lambda` and collinear `residual_mu_c`), Metal IVF (`rerank_on_cpu`), list count, probes, depth, backend and threads, optional MaxSim `WARP_SELECT` candidate budget |
| `hybrid` | Synthetic topic terms and dense search, BM25 k1 and b, weight, score fusion or rank fusion and its rank constant |

- The build axes include all five v3 codecs, all twelve L5 encoder/companding/alpha choices, rotation seed, PQ training iterations and optional fused Metal E8 encoding. The three v2 modes run through CPU resource lookup. E8Q is dense-only. Packed10 requires dense PQ4D. Grouped9 requires PQ4D. The CPU preset includes IVF. Real matrix inputs cover dense, resource and dense IVF search.
- Filters select all documents, even rows by ID or mask, the same subset by MaxSim bitset, or no rows. The quick grid uses all rows and even-row masks. The full grid adds the other forms. RIDs map one-to-one to row numbers. Alias stress, model inference, text judgments, file corruption and arbitrary metadata are outside this grid.
- Search depth applies when refinement is stored and to IVF. Split-plane selection requires one unfiltered Metal query, uniform L5, over 512 documents and depth at most 512. Batch comparison excludes the split-only path. Backend requests that resolve to a different CPU implementation are marked unavailable. Metal labels describe requests and do not guarantee that every internal operation used a GPU.
- This is exhaustive within the declared domains. Repeat with other sizes, dimensions, seeds or numeric choices as needed. An exhaustive run over all possible numeric inputs is unbounded.

## Reading a receipt

The first line records the plan and input identity. Each case records settings, build time and index bytes, ordered-ID digest, hits, reference slots, shortfall, first eight misses and worst query loss. Repeated build costs belong to one index. Hybrid bytes cover the dense index only. The last line reports counts, observed ranges and elapsed time. Missing summaries indicate incomplete runs.

The reference normalizes vectors and computes exhaustive FP64 cosine or token MaxSim in blocks. Exact ties favor lower rows. Filters and the requested score floor apply to the reference before counting hits. Hybrid recall counts same-topic documents up to k. This checks the synthetic task separately from vector agreement. Empty references receive no recall credit.

The first pass validates results and warms the handle. Additional passes time only lookups. QPS counts queries, latency measures whole calls, and p99 requires at least 100 calls. The last batch can be short. Use more queries and repeats for stable timing. Compare only like workloads at matched recall.

The command fails on malformed results, forbidden IDs, build or search exceptions, or a completely unavailable backend grid. Without quality gates, `measured` means structural checks ran. Set `--min-recall` and/or `--max-misses-per-query` to require quality. Missing reference evidence or unavailable backends then fail the run. Empty filter controls are tracked separately. `--require-batch-parity` requires width one and another width and rejects changed ordered IDs, even at equal recall.
