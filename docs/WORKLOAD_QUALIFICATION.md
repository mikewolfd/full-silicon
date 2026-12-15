# Qualifying a workload change

Keep the current model settings until the candidate passes on every intended workload and its unaffected controls. [The evidence report](WORKLOAD_ACCEPTANCE.md) records what has been checked so far. A `PASS` from `run` or `compare` describes a benchmark comparison. Only `qualify` checks the evidence for a predeclared decision. It never changes a product setting.

## Qualify external structured answers on Gemma

Freeze the JSONL records before running Category 7. Give each record a unique `id` and use that exact ID as `case` in the schedule. Include `case_sha256` in every expected entry. Compute it over the original record with `json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)`, a final newline and UTF-8 encoding. A schedule of IDs alone still works for descriptive comparisons. It leaves qualification unverified.

The grammar can force a different sequence when property order changes. Store `schema_sha256(record["schema"])` from [workloads.py](../scripts/bench_lib/workloads.py) in each expected entry **before** sorting keys for storage. Otherwise the checker uses the embedded schema when available or checks consistency against the first observation. This last case detects differences between runs but cannot verify the original field order.

Read `diagnostics.effective_options` for observed changes. The configured batch size can exceed actual concurrency. Inspect `observed_batch_size` and the per-call slot counts in `buffered_requests`. A buffered call counts as one request. Its usable items become available together, after the call returns. A missing or incomplete result cannot provide a first usable output time. A requested width never reached by the decoder cannot qualify.

## Freeze one question

Choose the [scenario](WORKLOAD_SCENARIOS.md), subtask, model checkpoint, interface, route, chip, sampling settings and batch width. Split short and long inputs and outputs, cold and warm sessions, and interactive and batch use. Count a source document once for exactness. Keep the same case order in both arms and all repeats. For subjective tasks, freeze the grading rubric and independent evaluators before collecting the trial.

The expected list must exist before the first run. [The small example](../tests/fixtures/workloads/manifest.json) illustrates the identifiers. Keep excluded routes in `ineligible` with a reason. A missing, extra, skipped, duplicate or invalid observation, mismatched pair or failed repeat prevents a passing comparison. Run the [positive and negative controls](../tests/fixtures/workloads/controls.json) before relying on a scorer.

For example, expand a frozen list of distinct page IDs into a schedule. Use the names reported by the selected worker. The example assumes the preselected PureDocBench pages and the matching dataset manifest are available locally. `held_out` requires documented separation from tuning and earlier selection. Leave it false for exploratory work.

```python
import json
from pathlib import Path
from scripts.bench_lib.workloads import validate_manifest

ids = json.loads(Path("page-ids.json").read_text())
native = ("--ocr-suites puredocbench_en --puredocbench-track real "
          "--ocr-backend auto --ocr-model x4v --ocr-batch-size 1 --output-format markdown")
plan = {
    "qualification": {
        "metric": "throughput", "phase": "warm", "batch_size": 1,
        "max_cycles": 3, "held_out": False, "lossless_drafting": True,
        "baseline_flags": native, "candidate_flags": native + " --speculative off",
    },
    "expected": [
        dict(scenario="layout-conversion", subtask="real-photo-page",
             model="x4v", interface="_worker", route=f"PureDocBench-EN({len(ids)})",
             chip="Apple M4 Pro", option_pair="ocr-auto-off",
             arm=arm, case=page, cycle=cycle, repeat=repeat)
        for cycle in range(1, 4)
        for arm in ("baseline", "candidate")
        for repeat in (1, 2)
        for page in ids
    ],
    "ineligible": [],
}
validate_manifest(plan)
Path("plan.json").write_text(json.dumps(plan, indent=2))
```

## Measure the same work

Use `fast-worker` on the same machine for both runs. In each cycle the order is baseline, candidate, candidate, baseline (ABBA). Six repeats per arm give three cycles. First run identical options in both positions (A/A). Check the output and the lock and memory readings before spending the trial budget. A hard correctness or memory failure ends that comparison. If the planned precision cannot be reached, record `UNRESOLVED`. Keep the original reports.

```sh
baseline=$(.venv/bin/python -c 'import json; print(json.load(open("plan.json"))["qualification"]["baseline_flags"])')
candidate=$(.venv/bin/python -c 'import json; print(json.load(open("plan.json"))["qualification"]["candidate_flags"])')
run_page_comparison() {
  .venv/bin/fast-worker run --profile bench --cpu-cores 2 --sync none -- \
    .venv/bin/python scripts/benchmark_outcomes.py run --local-files-only \
    --packages fast-ocr --slice standard --gauntlet-manifest selection.json \
    --expected-manifest plan.json --workload-scenario layout-conversion \
    --workload-subtask real-photo-page --option-pair ocr-auto-off \
    --abba-rounds 6 --abba-compare "native:$baseline" "test:$1" --json-out "$2"
}
run_page_comparison "$baseline" calibration.json
# After calibration meets the planned precision
run_page_comparison "$candidate" trial.json
.venv/bin/python scripts/benchmark_outcomes.py qualify \
  --expected-manifest plan.json --calibration calibration.json --trial trial.json \
  --parity parity.json
```

`--dry-run` on `run` shows the planned order and options without dispatching model work. For separate runs, use the same manifest, `--arm baseline` or `--arm candidate`, and [the comparison command](../tests/fixtures/workloads/README.md). A descriptive comparison cannot establish that both arms omitted the same page unless it has a frozen list.

## Read the result

| Verdict | Decision |
| --- | --- |
| `FAIL` | Reject the result. Inspect failed IDs, child verdicts, mismatches, memory limits and any confirmed regression. |
| `UNVERIFIED` | A required measurement, control, held-out dataset or applied setting is missing. Keep the previous behavior. |
| `UNRESOLVED` | The sample, precision or confirmation is insufficient. Use only the predeclared expansion budget. |
| `PASS` | This one measured slice meets its criteria. Review all other affected slices, controls and user approval before adoption. |

The command exits nonzero except on `PASS`. The [gate implementation](../scripts/bench_lib/workload_qualification.py) retains each leg and reports paired 95% intervals by resampling whole cycles. The minimum is three cycles with 30 completed requests and 30 seconds per leg. For first-output percentiles, collect at least 200 requests per arm. Keep first useful output separate from end-to-end time, including waits, retries and verification. Report buffered delivery as buffered.

| Question | Threshold for the interval |
| --- | --- |
| Can identical settings reproduce the result? | A/A ratio from 0.99 through 1.01. Apply the check to first-output latency for interactive trials. |
| Does a throughput change help? | `metric=throughput` requires at least 1.10 times the validity-weighted score per second. |
| Does an interactive change help? | `metric=interactive` requires at most 0.90 times the first useful output latency and at least 0.98 times throughput. |
| Are unaffected tasks protected? | `metric=control` requires at least 0.98 times throughput. Include `first_output=true` where relevant. |
| Are slow responses protected? | The 95th-percentile first useful output latency ratio must stay at or below 1.05 where measured. |

An interval that crosses a threshold or a same-arm spread above half the decision margin leaves the result unresolved. Use `--confirmation` with a fresh matched report before rejecting on timing alone. Both combined memory including mapped weights and sampled host wired memory must stay at or below 78% of measured capacity. Require no swap growth and no device guard trip. Missing readings cannot count as zero. Sampling at the boundaries and every 250 milliseconds can miss shorter wired-memory spikes.

The standalone benchmark can skip an optional package. A planned run and a paired comparison require every observation. Qualification checks both arms against the cases that passed during calibration, so a shared regression fails even when the two arms agree.

When only the benchmark’s generic throughput threshold fails, qualification retains the warning in `benchmark_timing_reasons` and uses the thresholds above. The saved comparison must show that quality and memory passed. Missing coverage and failed repeats still block qualification.

## Attach supporting evidence

- For lossless drafting, `--parity` supplies the same scenario through option-pair identifiers, `temperature=0` and one pair per case. Each pair holds `case`, `document_id`, `off` and `on` token ID lists. Include `off_top2` and `on_top2` keyed by token position for mismatch analysis. Stop on the first difference. Require 30,000 matched tokens from independent sources per chip, checkpoint and path. For transcription and layout conversion include at least one output of 1,024 tokens or more on each path. Report counts with the result. A sample cannot prove equivalence on other inputs.
- Fixed templates, ledger matching and arithmetic require `--deterministic`. Supply an `expected_manifest`, the same `dataset_lock_sha256` and `observed` records. The baseline route must be `direct-rendering`, `key-matching` or `arithmetic` respectively. Compare the same candidate on every case. Each observation includes its full ID, `status`, `gate_verdict`, `valid`, `score` and `wall_sec`. [The controls](../scripts/bench_lib/workloads.py) compute reference results from the inputs.
- A worker must identify the checkpoint, phase, request count, batch width, case IDs and applied settings. A request flag alone never proves that an engine used it. The serial OCR path records backend, completion, drafting and token counts per page. Other workers may lack these observations or `first_useful_seconds`. Their affected claims stay unverified.
- For grounding, `GenRMScorer.audit_ragtruth_claim` retains what reached the judge and its verdict. Review support, contradiction, absence and valid empty values separately. Missing evidence or invalid judge scores block a repair.
- Keep tool calls inert in evaluation. Generated code needs an isolated runner without host mounts, credentials or network access and with resource limits. The supplied controls never execute generated code.
