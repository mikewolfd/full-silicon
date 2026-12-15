# Profiling ML workloads

Use this procedure for every ML idea, design review, optimization and validation. Start with a prediction for one request and for several batch sizes, including a batch above eight. End with separate decisions for each tested workload, batch size and memory budget. Identify predictions, measurements and unresolved questions explicitly.

## Define the comparison before running it

1. Freeze the task, ordered examples, source IDs, reference answers, checkpoint, tokenizer, generation limits, context lengths, offered load and warmup. Record chip, software versions, weight format, cache and state precision, backend, routing and fallback behavior. Changing any of these can change the result.
2. **Track accuracy independently per capability (signals, not blind absolutes).** Set a target floor and tolerable loss for each capability against a named reference so regressions stay visible. Inspect individual failures, including shared errors, omissions and critical substitutions. Keep raw scores and judgments separate. Use small public sets for screening and adequately powered held-out cases for qualification.
3. Define acceptable service for the workload. Measure time to first token and tail latency for interactive use. Measure correct work per second for offline work. Include queueing, retries and incomplete requests. Keep raw token rates for diagnosis.
4. For the initial offline Qwen4 extraction and tool-use comparison, use **one percentage point** of loss per capability, **zero critical substitutions** and, for memory savings, **10% lower correct work per second** against the matched baseline as reference signal thresholds. Judge each case independently and decide holistically when weighing real trade-offs. Set reference thresholds for other tasks from their own requirements.

## Always cover single and batched execution

**B** is the number of examples processed together. For serving, distinguish batch width from queued demand, total examples and tokens per prompt.

- Analyze **B=1**, intermediate batches and **B>8** even before writing code. Start with **B=1, 2, 4, 8, 16** where supported. Add the production size, thresholds such as 6 or 9, and 32 or larger when relevant. For other ML workloads use the equivalent unit, such as pages, queries or training examples. Distinguish microbatch size from gradient accumulation.
- At B=1, inspect startup, prompt processing, serial decoding and per-request latency. At larger B, check aggregate throughput, per-request tail latency, memory per sequence, expert reuse, cache precision, padding and incomplete final batches. Compare shared and unrelated prompts when reuse matters. Hold case mix and demand constant for paired trials.
- Record requested, configured, admitted and observed active B, including changes as requests finish. Identify the actual kernel and precision per phase. A request for 16 that runs at four supplies evidence for four only. A padded width of 16 alone cannot prove 16 active requests.
- Validate each feasible regime. A narrow probe can reject an idea early. When a batch is unsafe, unsupported, unmeasured or stopped by a failed prerequisite, record the reason and the largest verified B. Never weaken a guard or project a result from B=1 or B=8 to B>8.

## Apply five memory buckets to each configuration

Use the largest observed whole-job peak in **bytes**, including loading, warmup, prompt processing, generation and release. Include weights, mapped memory, caches, recurrent state, temporary buffers and co-resident application data. Avoid double counting overlapping measurements. Separate estimates from observed peaks. For multi-process harnesses, report `max(worker_pgrp_peak, child_lifetime_max_phys_footprint)`, because parent coordinators and periodic worker samplers can both miss a child process group's true peak. Conversely, measure model residency in a standalone process rather than a full-vocab KL harness (which adds logit buffers), and run heavy calibration phases in separate subprocesses to avoid spurious swap.

| Bucket in decimal GB | 80% budget in GB | 78% budget in GB | Binary `wiredPolicy` in GB *(fraction)* | Binding cap (`min(78%, wired)`) |
|---:|---:|---:|---:|---:|
| 8 | 6.40 | 6.24 | 6.185 *(0.72)* | **6.185** |
| 16 | 12.80 | 12.48 | 12.370 *(0.72)* | **12.370** |
| 24 | 19.20 | 18.72 | 18.554 *(0.72)* | **18.554** |
| 36 | 28.80 | 28.08 | 28.411 *(0.735)* | **28.080** |
| 48 | 38.40 | 37.44 | 38.655 *(0.75)* | **37.440** |

Compare integer bytes with `bucket_GB × 1,000,000,000 × percent // 100`. Use the chosen policy consistently, normally 80% (or 78% for tight residency gates). Apply the Two-Cap rule: `wiredPolicyBytes` (`placement.py` / `runtime_lessons.py`) bounds wired Metal memory using binary GiB (`mem_gb = hw.memsize / 2^30`, piecewise `0.72` for `<= 24 GiB`, `0.735` midpoint for `36 GiB`, `0.75` for `>= 48 GiB`), while decimal `78%`/`80%` bounds whole-job `phys_footprint` (and `runtime_lessons.py` also clamps with `min(recommendedMaxWorkingSetSize, safe_cap)` — e.g., `48 GiB` macOS 26.6 reports `40.201 GB = 78.00%` of `48 GiB`, `max_buffer_length = 30.151 GB`; note `48 GiB` `wiredPolicy` `38.655 GB` exceeds `37.44 GB` decimal `78%`, so always report the binding cap). Keep binary GiB distinct. A peak exactly at the cap fits. Record the smallest fit and every larger fitting bucket for the same configuration. A measurement can inform all five buckets on one host. Chip-specific throughput and changes in execution under pressure need separate evidence.

## Make two independent decisions

Run matched, repeated comparisons in alternating order after warming GPU clocks (single-order un-warmed microprobes can attribute `1.2–1.3×` cold-clock ramp-up to a complete no-op flag — always inspect the kernel dispatch predicate too, e.g., `gdn_kernels.py:1047`). Check every repeat for correctness, peak, service and evidence integrity. Preserve failures. Missing measurements, unmatched cases, timeouts, paging or swap growth prevent qualification. Report uncertainty and retain ties when the difference is within measurement noise.

- **Speed** chooses the fastest qualified configuration within the memory cap. Use lower peak memory to break a demonstrated speed tie.
- **Memory** chooses the lowest measured peak among qualified configurations meeting the service target. Use speed to break a demonstrated memory tie.
- **Treat "hard" floors and ceilings as signals, not absolutes.** Always go with what is best **holistically** across real end-to-end quality, speed, memory fit, and complexity. Scripted `KILL` thresholds and fixed floors/ceilings (e.g., `80%` `</think>` close rate, `1.08×` speed bar, or narrow screening cutoffs) flag trade-offs to review — do not let an arbitrary cutoff block a strict Pareto win or select a worse overall configuration. Keep every raw number, missed target, and caveat visible, and explain why the chosen option wins holistically. Keep genuine physical, safety, and correctness boundaries intact (real OOM/swap pressure, silent corruption, and valid evidence).

For each workload and batch, report capability scores and changes, critical cases, service metrics, peak bytes, fitting buckets and the two decisions with reasons. State when no candidate qualifies. For PTQ evaluations (`fs-e4w5`, Row 291), disable serving loop-breakers (`repeat_penalty`, `abort_on_catastrophic_loop`) and never project teacher reference hidden states through a candidate quantized `lm_head`. Never pool across loads to hide a regression or change serving defaults on a screening result.
