# Qwen4 startup preflight on 12 December 2026

**Keep the model load on hold.** Two of six M5 controls finished. The live parent stopped the other four on contention. No block completed the default, suppressed, suppressed, default sequence. No eligible pair establishes a pressure improvement. The [measurements and receipt hashes](startup-preflight.json) preserve each attempt, including failures. The [earlier loads](startup.md) remain the last direct evidence of paging under model construction.

## What the controls showed

The M5 ran macOS 27.2.1, Python 3.13.18 and MLX 0.32.5 with a 24 GiB physical capacity. A uses the default child bytecode setting. B passes `-e PYTHONDONTWRITEBYTECODE=1` through the worker. Both launch the parent with `-B`. Every control used an isolated child, the original oQ3e snapshot, `--probe control --sample-residency`, strict scheduling and zero automatic retries. A failed control ends its block. Missing arms stay missing.

| Block | Arm | Live scans | Wired samples | Scheduler ticks | Disposition |
|---|---|---:|---:|---:|---|
| First fresh bundle | A | 63 | 55 | 7 | Passed |
| First fresh bundle | B | 10 | 8 | 1 | Interrupted, two contenders. Category recording came later. |
| With category reporting | A | 37 | 34 | 4 | Interrupted, high CPU use |
| Fresh bundle after quiet check | A | 7 | 6 | 1 | Interrupted, indexing or backup |
| Pre-staged identical sources | A | 63 | 56 | 6 | Passed |
| Pre-staged identical sources | B | 48 | 42 | 5 | Interrupted, indexing or backup |

The scheduler reported zero contended ticks in all six jobs. The live process scan detected four interruptions. They count as failures even when the scheduler sampled a quiet host. All six recorded unchanged page-out, swap-out and swap usage counters. Every parent finalized its lock window. An interrupted child can lose its in-memory phase history. Its parent retains the stop reason and pressure readings.

The second fresh attempt added anonymous category reporting. Before the next block a separate 30-second quiet check passed 68 live process scans, 85 wired readings and ten scheduler ticks. Indexing or backup then interrupted the first control. For the final block the worker copied and hash-checked 224 files into each of four private work directories in advance. Two arms ran from separate copies using the same node and `--sync none`. The worker rechecked hashes and removed those copies after the block stopped. Background activity occurred with both staging policies. These observations cannot attribute it to extraction.

## What wrote data before the first sample

A separate CPU pilot used the same source and interpreter in two fresh bundles and opened no checkpoint. Parent `-B` left bytecode generation enabled in the default child. It created 67 files and recorded 6,766,592 written bytes. Explicit suppression created zero files and recorded zero writes. The pilot establishes flag propagation and a source of import writes.

The two successful residency controls both used A. Each started at zero written bytes, reached 7,352,320 after initial imports and 9,998,336 by the first phase. The count stayed flat through close. Each produced 103 bytecode files. The process measurements do not identify the owner of historical host page-outs. Neither B control completed, so the full effect on startup remains unknown.

The scheduler estimated 19.59–19.60 GiB available at launch in those two successful controls. After sampling, free pages accounted for 2.84 and 2.80 GiB. The checkpoint already had 6.76 GiB resident in each. File-backed pages can overlap those measurements. Do not add them together. The previous native load reached 15.535 GiB active and earlier jobs paged even when starting above 16 GiB free. The pilot's write reduction supplies no evidence of a comparable reduction in required resident memory.

## What the checkpoint requires

The [header probe](../../../scripts/bench_lib/qwen4_layout.py) verified the pinned index and config and read 456,741 bytes of shard headers including length prefixes. The reports matched on replay. Shards 1 and 2 contributed no tensors to the main lazy load with embeddings mapped separately and multi-token prediction disabled. Mapped tables have their own lifetime. The model’s 40 layers span two, three and four files in groups of 10, 29 and one. The index and headers agree for layers 0, 9, 17, 18 and 39. Both 17 and 18 complete on shard five.

| Quantity | Logical bytes | Meaning |
|---|---:|---|
| Selected tensors | 16,676,699,392 | Sum of newly selected tensor bytes, counted once |
| Largest staged dictionary | 6,509,678,592 | Previously unfinished tensors plus new lazy references on shard five |
| Largest evaluated partial set | 1,546,856,512 | Evaluated tensors still awaiting completion, on shard four |

The predictor yields 71 partial evaluations, 42 component completions and one head operation. These are predictions from headers. The last two byte counts describe subsets of selected tensors. Neither measures extra physical memory. Reordering loads has no demonstrated peak saving here.

## Requirements before a new load

1. Use a sustained quiet host and a worker that supplies first-attempt and fencing information to the live child. Worker build `6af5bfd2` differed from client `6c8bc658`. Completed receipts confirmed attempt one, while the running children lacked live proof. Preserve the older controls for analysis. No shared daemon restart occurred.
2. Run a whole new A–B–B–A block with one source, interpreter, checkpoint, host, limits and staging policy. Set worker retries and contention reruns to zero. Preserve the recorded workload and host settings. Keep M4 Pro independent. Its host was externally busy and its checkpoint differs.
3. Check each initial and post-residency VM reading within half a percent of host capacity between paired arms. This diagnostic tolerance was fixed before the trials. Also require overlapping observed ranges, matching shard residency, initial I/O and read deltas, both write reductions and complete clean telemetry. The startup child must fall within the repeated B ranges. Independent review must document a material reason to expect less pressure before creating a record with [freeze_admission](../../../scripts/bench_lib/qwen4_admission.py). The implementation currently supports bytecode suppression only. A different intervention requires separate review and tests.
4. Only then pass the record and its SHA-256 to `--probe startup --sample-residency --admission FILE --admission-digest HEX` in a strict job. Check measured load, synchronization, close, process exit and lock release. Reject any invalid boundary. Keep the production loader and dispatch settings unchanged.

## Qualification remains pending

The M5 oQ3e tokenizer reproduced the [frozen inputs](action-inputs.json) byte for byte at requested B=1, 2, 4, 6, 8 and 16. All 16 expected answers were reachable under their grammars. Qwen4 preflight refused B=16 at all five simulated host sizes. No request was admitted or generated in this investigation. Run supported smaller models separately for B>8. Both comparison runners refused all three incomplete historical reports, and the replay reproduced 160 ordered scores.

After clean startup, establish B=1 extraction and exact tool behavior, review the 16 development cases individually, then expand admitted widths. Compare E8 and L5 on the same Q4 source. Keep native oQ3e separate. Require at most one percentage point of loss for each capability, zero critical substitutions and at least 90% of baseline correct work per second on every repeat for the memory objective. Rank speed and memory separately for each workload and observed batch. Apply one worst valid full-job peak to every fitting decimal bucket at 80% and report 78% separately. All ten decisions remain open.
