# Evidence for workload settings

**Keep the current defaults.** Selecting a preset can change how a model produces an answer. It cannot establish that the answer is correct. On one synthetic invoice, Gemma returned a complete object matching the schema. Two of five fields matched the reference. The invoice ID, blank purchase order and calculated balance were wrong.

The measurements below are historical. They cover the isolated implementation based on `eafd5646` with the existing inventory and local presets preserved in `2e756c83`. The [15 scenarios](WORKLOAD_SCENARIOS.md) and four bundled overrides are unchanged. Recheck each execution path before applying these measurements to a different build. In particular, the current Gemma rolling answer pass cannot draft. No result here establishes a new speed or lossless drafting guarantee.

## What the checks establish

The [controls](../tests/fixtures/workloads/controls.json) contain 20 answer pairs across 15 scenarios. The CPU tests check that all 20 expected answers pass and all 20 deliberately wrong answers fail. They also test the three direct baselines and an unavailable code runner. These are tests of the scoring logic. A model must still answer independent examples.

**Verified** below applies to the stated example or software behavior. **Inherited** means the preset leaves the command’s normal policy in place. **Unsupported** means a request is refused or a required capability is absent. **Unverified** means required evidence is missing. **Unresolved** means the sample cannot support a decision. A refusal can pass a negative test and earns no task credit.

### Requests for text or data

All generated examples in this table used the local Gemma 4 E2B command-line model on an Apple M4 Pro with 48 GB of memory, GPU mode and zero temperature. The tests used separate processes without an explicit warmup. The checks with the synthetic invoice are visible examples, so they cannot qualify a default.

| Scenario and subtask | Settings and evidence | Decision |
| --- | --- | --- |
| `question-answering`, literal span and missing answer | Inherited. Session suffix lookup ran. The 107-token source and three 2,699-token contexts with the fact first, in the middle and last all returned `0007`. The 2,643-token context without it returned the requested missing-answer marker. | Verified 5 of 5. Retrieval versus full context, paraphrases and multi-source synthesis with citations remain unverified. |
| `original-writing`, title and longer instructions | The preset disabled drafting. Native and preset text hashes matched on four IFEval prompts. Three passed their instruction checks with 105, 309 and 365 output tokens. Both arms hit the 512-token cap on the fourth. The title control rejects a truncated title. | Verified 3 of 4 on each arm. A blind comparison of long-form quality remains unverified. |
| `structured-extraction`, copied, normalized, absent and computed fields | Inherited suffix lookup with a JSON schema. The invoice used 121 prompt and 55 output tokens. The ISO date and missing shipping address were correct. The ID, blank order field and balance failed. The expected balance is `2 × 250 + 350 − 100 = 750` cents. | Failed value check. Field conflicts, null, omission and blank are separate control outcomes. |
| `template-completion`, fixed receipt | Inherited. The CPU reference renderer fills known slots and compares the fixed bytes, including repeated spaces and a blank field. | Verified control. Generation for unresolved slots is unverified. |
| `editing-revision`, typo, redaction and patching | Preset selected suffix lookup. One 36-token prompt produced the same 12-token correction in both arms. The CPU redaction control protects a longer, similar identifier. | Verified example. Long edits, batched edits, revision-specific patches and general draft parity are unverified. |
| `summarization-rewriting-translation` | Inherited. The CPU control checks an attributed quotation and retained facts. | Verified control only. Summary coverage, audience adaptation and independent language assessment need separate evidence. |

### Documents and visual interpretation

The hardware example uses `fast-ocr run` on the M4 Pro and a one-page PDF containing a title, three columns and three ledger entries. All five outputs retained their initial decode. The test checked the codes `0007`, `0012` and `0100` separately from row and column structure.

| Scenario and subtask | Settings and evidence | Decision |
| --- | --- | --- |
| `verbatim-transcription`, native text, scan and ledger | Text output retains running lines. Auto selected Ovis x4v. Both auto and forced Ovis produced tab-separated rows matching the header and all nine data cells. Explicit Apple Vision preserved the three codes as lines. | Verified literal codes on all three routes. Vision alone supplied no grid. Unsupported table shapes preserve raw text and fail the plain rendering. |
| `layout-conversion`, heading, reading order and table | Usual Markdown cleanup. Auto and Ovis reproduced all ledger rows. The three-page native test also checks retained titles independently of body text starting with `Orchard`. Removed running lines have a page association. | Verified the example and CPU header regression. Faithful conversion of arbitrary pages remains unverified. |
| `visual-interpretation`, checkbox or diagram | Inherited. The CPU pair changes one marked box while keeping labels fixed. | Verified scorer. Visual inference by Gemma or Qwen4 and chart interpretation remain unverified. |

A transcript with `complete=false` can contain readable text. Inspect `incomplete_reason`, `initial_raw_text`, `raw_text`, `attempts` and the selected output before using it. Diagnostic JSON is available on failure. A combined transcript requires every page to be complete. Directory output keeps complete documents and reports failed inputs. The blank-scan check is a heuristic. A non-text picture may be marked unreadable, and very faint marks can escape detection.

### Decisions, calculations and sessions

These controls ran on CPU with fixtures or controlled callbacks. No model score or index change is implied.

| Scenario and subtask | Settings and evidence | Decision |
| --- | --- | --- |
| `comparison-reconciliation` | Inherited. Direct key matching retains both row positions, duplicate keys, additions, removals and totals. | Verified deterministic control. Ambiguous entity matching remains unverified. |
| `classification-search-ranking` | Inherited. Checked label order and a ranked list separately. Keep BGE, EmbeddingGemma-2 and PPLX prefixes, vector bases, dimensions and chunk settings fixed. Laya labels, Kev experiments and Skywork preferences serve different questions. | Verified controls. No new recall, unknown-label, preference or index claims. |
| `calculation-reasoning` | Inherited. Integer arithmetic reproduces the invoice subtotal and credit. GPT-OSS serving tests distinguish 32, 511 and 512 token policies, explicit effort and disabled thinking. | Verified arithmetic and dispatch tests. Model arithmetic, reasoning quality and time to a usable final answer remain unverified. |
| `code-queries-tool-calls` | Inherited. Inert call and no-call controls check the tool name and typed arguments. Protocol tests keep tool result IDs. Required tool selection is refused where the service cannot enforce it. | Verified controls. Completion, infill, new programs, edits, executed SQL and tool effects remain unverified. No isolated generated-code runner was available. |
| `verification-repair` | Inherited. GenRM’s opt-in audit records source ranges, omitted evidence, token limits and retries. The 4,022-character source retains the only support. Formatting the 12,022-character source omits it. Unavailable evidence or nonfinite scores prevent repair. | Verified with callbacks, including a fresh evaluation of the relevant passage. No live judge accuracy claim. |
| `multi-turn` | Inherited. Interleaved facts, corrections, replay, eviction and tool results have distinct checks. | Verified control logic. Sustained mixed-user throughput and real tool waits remain unverified. |

## Serving and measurement checks

Run the [gateway probe](../scripts/check_workload_routes.py) against local weights under `fast-worker`. A plain request asks for `BANANA`. A conflicting schema permits only a one-field object containing `ok` or `blue`. A stop at `NANA` must leave `BA`. Tests send incompatible schemas concurrently, require a subsequent plain response and check that eviction releases the worker. Each first-request rotation covers plain, structured, streamed plain and streamed structured output, with native drafting settings and with drafting explicitly disabled, before and after eviction.

```sh
.venv/bin/fast-worker run --profile gpu --sync none -- \
  .venv/bin/python scripts/check_workload_routes.py qwen3 --rotate --output qwen3.json
```

The initial Qwen3 check on the M4 Pro returned HTTP 500 on a cold first call. After warmup both streamed and ordinary requests silently ignored a stop and a required tool. The revised worker runs native calls on its loading thread and records queue and service times. The first four-model check exposed an additional GPT-OSS streaming mismatch. After separating reasoning from final-answer output, all four models passed 11 functional checks and refused both requests requiring an enforced tool. No tools were invoked.

A single result chunk is buffered delivery. The sample showed buffered Qwen3, incremental Qwen4 native generation and rolling Gemma and GPT-OSS output. Gemma returned the short structured example in one chunk. GPT-OSS routes requests needing answer reserves through its native buffered path. These examples cannot establish interruption during a buffered call.

The [benchmark harness](../scripts/benchmark_outcomes.py) accepted the complete archived comparison with two matched pairs. It failed when a candidate was skipped, a baseline was missing, both errors left one surviving pair, or nothing matched. Frozen-list tests also remove the same case from both arms. Additional checks reject invalid items inside otherwise valid batches, adverse repeat diagnostics in either order, lost evidence, unobserved settings and missing memory readings.

See [qualification criteria](WORKLOAD_QUALIFICATION.md) for the distinction between useful controls, measured evidence and a promotion decision.

### Warm request overhead

A functional timing sample used Qwen3 on the same M4 Pro with an explicit warmup. Four fresh gateway processes ran in baseline, revised, revised, baseline order. Each process warmed all four requests and repeated each three times. All 48 timed responses matched their expected output. Times are median client wall time in milliseconds, six observations per cell, from one cycle under shared machine load.

| Request | Preserved starting point | Integrated serving at `f89f7775` |
| --- | ---: | ---: |
| Plain | 88.28 | 87.97 |
| Strict object | 52.84 | 52.27 |
| Streamed plain | 87.50 | 87.61 |
| Streamed strict object | 52.72 | 51.88 |

The largest observed difference between medians was under one millisecond. This sample has too few independent runs to distinguish overhead from ordinary variation. It does not measure parallel capacity, the later direct API changes or latency to the first useful token.

### Layout conversion on real pages

The M4 Pro ran the standard outcome harness on four preselected English PureDocBench pages from the real track. A warm Ovis OCR3 x4v worker produced Markdown one page at a time at 300 dpi. We ran one four-leg cycle with native settings in both arms, then one cycle with drafting disabled in the candidate. All 32 page observations completed. Each setting reproduced the same four scores on its repeats.

| Page | Native draft tokens | Draft tokens with drafting off | Native score | Score with drafting off |
| --- | ---: | ---: | ---: | ---: |
| Release notes | 505 | 0 | 0.927432 | 0.927432 |
| Course catalog | 1,153 | 0 | 0.884670 | 0.884670 |
| Utility bill | 1,718 | 0 | 0.456187 | 0.456961 |
| Meeting memo | 5,348 | 0 | 0.981756 | 0.981756 |

The native worker reported `vision+self` on every page. The candidate reported `off`. These observations verify that the switch worked. The utility bill score changed, and the other three scores alone cannot establish identical text. Peak combined memory including mapped weights reached 6.58 GB rounded up. Sampled wired memory stayed below 18% of capacity. No leg recorded swap growth or a device guard trip.

**Qualification returned `UNVERIFIED` with exit code 1.** The run used visible examples and shared machine capacity, with four requests per leg. Even identical settings produced a throughput ratio of 1.0331, outside the allowed 0.99 to 1.01 range. We used the second cycle only to check dispatch and scoring. Timing remains unresolved. A decision would require independent held-out pages, adequate calibration, repeated cycles and matched token evidence.

### Cold starts, reloads and concurrent requests

On the M4 Pro, each model passed 25 response checks and 16 clean evictions. Each refused both enforced-tool requests with HTTP 400. The four completed sequences used 64 distinct worker starts, with cold and reload checks for all four first requests under both drafting settings. All successful calls reported the dispatch route and effective settings. Disabled drafting appeared in the effective settings on all the relevant routes.

| Local model | Plain stream | Schema stream | Worker queue delay for two simultaneous schemas, ms |
| --- | --- | --- | ---: |
| Qwen3.5 4B | Buffered batch | Buffered batch | 0.02 and 52.83 |
| Gemma 4 E2B | Incremental rolling | One chunk | 0.07 and 0.05 |
| GPT-OSS 20B | Incremental rolling | Incremental rolling | 0.07 and 0.04 |
| Qwen4 35B A3B | Incremental native | Incremental native | 0.01 and 607.11 |

Both conflicting schemas returned an allowed value for their own request on every model. On Qwen3 and Qwen4 the longer queue delay nearly matched the first request’s service time, 52.89 and 607.23 ms respectively. This is evidence of serialization for those two pairs. The functional probe did not measure sustained throughput.

The completed Qwen4 sequence followed three interrupted starts with HTTP 429 and one partial run that waited for another reservation after eight successful loads. The first refusal lacked a recorded reason. The revised probe identified scheduler reservations on the next two. The final run started from scratch and kept the gateway guard enabled. GPT-OSS passed the response checks, but system swap grew by 1,963.31 MiB during its run. That run fails the memory requirement for qualification. The measurement is system-wide and cannot attribute the increase to the model alone.

### Integrated regression checks

Before merge review, the M4 Pro ran 317 successful checks at `2e215709`. One optional Core AI test skipped because `coreai_opt` was unavailable. The repository guard reported zero errors and zero warnings. The comparison replay again accepted the complete input and rejected each of the four incomplete inputs. The shared wheel included all 15 catalog entries.

An independent check used simulated worker results through the actual benchmark command. A peak of 79% stopped the schedule even when final memory use was well below 78%. A peak of exactly 78% passed. A previously perfect case that regressed stopped the trial as soon as both matching observations arrived, in either order. A control with multiple batches in reversed order completed all eight legs.

An M5 ran 150 focused tests from an archive of the same revision. All passed. These CPU checks cover the scenarios, scoring, comparisons, document fidelity, gateway behavior and worker cancellation. The live model examples above used the M4 Pro.

The broader CPU sweep **did not pass as a single run**. It began at `f89f7775`, spanned the serving and qualification fixes and reached its 40-minute wall-clock limit in group 4 after 527 seconds of scheduler pauses. The continuation ran groups 4 through 6. Counting group 4 only from the continuation gives 5,941 passes, 39 skips and 13 failures before targeted rechecks.

| Initial failures | Follow-up |
| --- | --- |
| Three serving fixtures | The test engines now declare their supported options explicitly. The original response assertions pass. |
| OCR continuation and Gemma native validation | The continuation test now checks the retained attempt and all previous fields. Building the package’s existing native library satisfied the Gemma prerequisite. Both passed. |
| Seven checks covering embedding memory, worker timeouts, telemetry and latency | Each passed separately on the preserved starting point and on the integrated code. Those reruns do not establish stability under contention. |
| Metal kernel registry | The spill guard still finds the same seven unregistered `fast_shared._vpack_*` modules on both revisions. The workload changes do not touch these kernels or their registry. |

### Changes after independent review

Fable High and Sol xHigh independently reviewed `8546d4a4`. After the fixes, 299 focused CPU tests passed on the M4 Pro at `3341b703`. On the M5, 306 passed against the proposed merge with `ca46506f`. The difference comes from seven additional tests on the target branch. The repository guard found no errors or warnings. These checks cover software behavior. The live model measurements above predate the review fixes.

- Batch requests preserve an explicit chat template setting. Clients can send neutral sampling options. Failed or cancelled responses remain readable, but clients cannot continue from them. For Gemma with thinking enabled, use `stream=false` because the rolling stream cannot separate thinking from the answer.
- OCR joins an unfinished HTML table before formatting it. The final page must validate and a trimmed loop still blocks completion. A claim retry checks the complete selected passage and retains the original attempt. Explicit evidence ranges remain mandatory.
- Unsupported engine settings leave a healthy worker available. Buffered calls can finish after a disconnect. While a worker shuts down, the gateway reserves the larger of its last measured footprint and its catalog estimate until the process exits.
- The [qualification checks](WORKLOAD_QUALIFICATION.md) verify the comparison order, retain failed observations and detect answers lost by both arms after calibration. A standalone skip earns no credit in a paired comparison.

Preset selection remains opt-in. Production adoption still needs the relevant held-out evidence, including answer quality, coverage and memory checks. No new model option qualified for promotion.
