# Workload controls

`controls.json` contains constructed answers for the 15 workload scenarios. The paired results test whether each scorer accepts the intended answer and rejects a specific error. They do not qualify a model. Generated code remains `UNVERIFIED` without an isolated behavior runner. Tool calls are parsed as data.

## Freeze the comparison before dispatch

`manifest.json` illustrates a one-repeat comparison using two page IDs from [the pinned OCR slice](../../../configs/ocr_hard_slice_v2.json). Its `Test` chip belongs to the CPU fixture. For a real comparison, declare the actual chip, route, model, cases, option pair and schedule first. Each case has one baseline and one candidate per cycle and repeat. Record excluded routes separately in `ineligible` with reasons.

Pass the same `--expected-manifest FILE`, `--workload-scenario NAME`, `--workload-subtask NAME` and `--option-pair ID` to the standard `benchmark_outcomes.py run` command under the benchmark worker. The last three labels identify the trial. They do not select engine settings.

- For separate runs use `--arm baseline` or `--arm candidate` with `--json-out FILE`. Run `benchmark_outcomes.py compare BASE.json CAND.json --expected-manifest FILE` to check both saved reports.
- For a paired run supply `--abba-compare base:FLAGS cand:FLAGS`. Each four-leg cycle schedules baseline 1, candidate 1, candidate 2 and baseline 2. The default two rounds per arm make one cycle. The run reports the comparison and preserves the children.
- The worker supplies case IDs in `diagnostics.item_ids` or a single `case` field. Native workers default to interface `_worker` and the benchmark name as route. The model comes from the worker or its checkpoint, name, family, backend or package. For OCR, inspect `diagnostics.per_item_backend` for the route each page actually took.

A missing observation, duplicate, skip, wrong ID or failed child blocks scoring. Legacy reports can be checked for matching rows across arms. They cannot establish whether the same case was omitted from both arms without a previously frozen list.

Fixed templates, ledger joins and arithmetic also require their deterministic controls at qualification. The [baseline implementations](../../../scripts/bench_lib/workloads.py) use only the source inputs.

## Compare sources, fields and settings

[grounding.json](grounding.json) holds six development cases from one synthetic document and five evaluation cases from two other documents. All are visible regression examples. Reserve fresh documents for adoption decisions. The runner checks a good and a deliberately wrong answer per case through both the runtime validator and the offline scorer before loading a model. The original 20 control pairs for the 15 scenarios remain separate.

From a synced repository with local Gemma 4 E2B weights, use the same worker and chip for both splits. Each command prints JSON Lines. Redirect each to its own file.

```sh
rankings=tests/fixtures/workloads/grounding-local-rag.json
for split in dev eval
do
  .venv/bin/fast-worker run --profile gpu --est-sec 90 -- \
    .venv/bin/python scripts/check_workload_grounding.py \
    --split "$split" --dense-rankings "$rankings" > "grounding-$split.jsonl"
done
```

Each case runs at batch one. The first record lists the expected runs. Each observation preserves the original output and what the model actually saw. The final record contains three reports.

- `support` compares full text, the requested page or vendor, keyword matches and frozen dense matches. Rank all pages, then show either one or three in source order. An empty search differs from a failure. Missing evidence cannot earn credit for an answerable question.
- `fields` shows per-field checks, blank versus missing values and the operands used for a separate calculation in cents. Missing operands leave the balance unresolved. A computed total never replaces the model's answer in scoring.
- `settings` lists the cases and fields each change retained, lost or gained, including failures on both sides. It distinguishes unchanged execution, a setting that did not take effect and missing observations. The exit code reports execution errors. Read `passed` for task results.

The opt-in [validator](../../../packages/fast-shared/src/fast_shared/workload_grounding.py) accepts only the complete page formats in this fixture and assumes a unique invoice per vendor. Call `validate_grounding(request, shown, output)` with the exact page ID to text mapping shown to the model after checking schema and completion. Use `search_failed=True` on a failed lookup. Read the `safe` field separately from the raw answer. Use `score_case` only for offline evaluation. No gateway automatically rewrites answers.

### Rebuild dense rankings

The [builder](../../../scripts/freeze_workload_rankings.py) reads the pinned Git revision and cached BGE weights. Run it on a worker with access to the same local Git repository. Compare the result before replacing a reviewed fixture. The reader rejects a changed digest. Omitting `--dense-rankings` records the dense route as excluded.

```sh
.venv/bin/fast-worker run --profile gpu --est-sec 30 -- \
  .venv/bin/python scripts/freeze_workload_rankings.py \
  tests/fixtures/workloads/grounding.json > rebuilt-rankings.json
cmp tests/fixtures/workloads/grounding-local-rag.json rebuilt-rankings.json
```

The `local_rag` profile uses PQ4D with 16 centroids and reranks up to 128 candidates in FP16. These cases have only three to seven pages each. They check passage selection and answer quality. They cannot establish production recall or timing.
