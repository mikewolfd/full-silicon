# Qwen4 startup preflight on 12 December 2026

**The M5 worker now proves the live launch. Model startup remains on hold.** Two of ten no-load controls finished across the [initial six](startup-preflight.json), [next two](startup-interruptions.json) and [two after the worker update](startup-m5-update.json). Neither complete control had a matching treatment. The [earlier loads](startup.md) remain the last direct evidence of paging during construction.

## Sustained quiet observations after the update

**None of four strict checks stayed quiet for 90 seconds.** Each stopped at its first live interruption. The [observation records](startup-quiet-windows.json) include the report and worker receipt hashes. These are readiness checks on `0585b3fd`. They did not sample the checkpoint or add to the ten earlier residency controls.

| Preceding observation | Staging | Seconds before stop | Live interruption | Process scans | Contended scheduler ticks |
|---|---|---:|---|---:|---:|
| Scheduler idle for 90.97 s | Fresh | 5.065 | High CPU use | 12 | 0 of 3 |
| Scheduler idle for 90.74 s | Fresh | 24.963 | Indexing or backup | 56 | 1 of 11 |
| On-device monitor quiet for 90.12 s | Fresh | 15.422 | High CPU use | 35 | 1 of 7 |
| Scheduler idle for 91.16 s | Prepared ahead | 15.612 | High CPU use | 36 | 0 of 7 |

The passive observer checked worker telemetry about every two seconds. A separate pausable CPU observer scanned processes directly, resetting the timer on contention or a sampling gap. The strict jobs then acquired an exclusive reservation and checked processes, paging and wired memory. They required a fresh first attempt and matching reservation, no automatic retries and no timed relaxation of strict admission. No strict check had missing wired samples, a process scan gap over one second, new page-outs, swap-outs or swap growth. All four finalized their locks.

Two interruptions fell between scheduler samples. A clean scheduler count alone would have missed them. The pre-staged check used the same readiness script and five verified private directories, one for the check and four for the planned comparison. The failed check prevented all four arms from starting. The worker rechecked the files and removed the copies. This result leaves the role of unpacking unresolved.

A seven-minute CPU observation during other scheduled work found only 1.54 seconds of continuous quiet. The final eight-minute observation looked for a longer three-minute opportunity and found 42.57 seconds at most. Its 1,030 samples included 305 interruptions, mostly compute activity. The longer search was diagnostic. The strict readiness target remains 90 seconds. An earlier observer launch used the wrong script filename and exited before sampling. Its receipt is recorded separately.

Resume when host activity changes. Preserve the process checks through close and require independent evidence of lower pressure before a model load. The absence of paging without weights cannot predict what happens during weight loading.

## What changed with the M5 worker

The M5 alone moved from worker build `6af5bfd20ac4` to `6c8bc6586cba` from published revision `ac1d134f`. The worker had no active jobs or reservations and received no new work during the switch. Its settings and hardware capabilities matched afterward. The coordinator and M4 Pro kept their previous versions.

A scheduled CPU probe on `2c39fbaf` ran the diagnostic subprocess without weights. The job and node hashes matched the receipt. The child reported a first attempt and reservation token 1, matching the worker record. The [isolated test](../../../tests/test_qwen4_admission_cpu.py) also rejects a requeue after preemption even if the attempt counter returns to one.

| Separate no-load attempts | Live scans | Wired samples | Scheduler ticks during execution | Outcome |
|---|---:|---:|---:|---|
| Fresh bundle, first default arm | 36 | 31 | 5 | Indexing or backup interrupted the run |
| Pre-staged private directory, first default arm | 32 | 28 | 4 | Indexing or backup interrupted the run |
| 90-second quiet check, separate from both blocks | 98 | 121 | 18 | Browser activity at 43.6 seconds |

Both default arms sampled all seven shards and recorded 10,018,816 bytes of process writes, 103 bytecode files and zero active MLX bytes at the last progress message. Host page-outs, swap-outs and swap usage stayed flat through teardown. Neither arm reached a valid close. The worker recorded a contender at the start of the fresh run and zero contended ticks during execution in both runs. The live monitor stopped both. The pre-staged trial used four hash-checked copies of 226 files. The worker verified the sources again and removed the temporary copies.

These results rule out a missing launch flag as the current blocker. They leave the cause of prior paging unresolved. Wait for a sustained quiet window before a new complete block. Keep each failed arm separate and retain the live checks through close. No batch ran and no memory bucket or optimization objective qualified.

## What the first six controls showed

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

The two successful residency controls both used A. Each started at zero written bytes, reached 7,352,320 after initial imports and 9,998,336 by the first phase. The count stayed flat through close. Each produced 103 bytecode files. The process measurements do not identify the owner of historical host page-outs. Neither B control in this initial series completed, so the full effect on startup remains unknown.

The scheduler estimated 19.59–19.60 GiB available at launch in those two successful controls. After sampling, free pages accounted for 2.84 and 2.80 GiB. The checkpoint already had 6.76 GiB resident in each. File-backed pages can overlap those measurements. Do not add them together. The previous native load reached 15.535 GiB active and earlier jobs paged even when starting above 16 GiB free. The pilot's write reduction supplies no evidence of a comparable reduction in required resident memory.

## What survived the next two interruptions

At `d97903a9`, the child began sending numeric progress through the existing output pipe. The parent keeps these messages separately from completed results on interruption or timeout. They cannot satisfy the admission checks. An independent 30-second quiet check passed 67 live process scans and ten scheduler samples before the next attempt.

| No-load diagnostic | After imports | At first phase | After sampling all seven shards | Bytecode files after sampling | Interruption |
|---|---:|---:|---:|---:|---|
| Default child, first arm of a stopped block | 7,356,416 B | 10,002,432 B | 10,002,432 B | 103 | Indexing or backup |
| Suppressed child, separate diagnostic | 0 B | 0 B | 0 B | 0 | Browser activity |

These are cumulative process writes. Both jobs used the same 224 submitted files. Both reached the last residency check with zero active MLX bytes and neither reached a valid close. The worker recorded one contended tick out of one on the default job and zero out of three on the standalone job. Live monitoring stopped both and the lock windows finalized with unchanged pressure counters. The standalone observation cannot fill a missing arm. The evidence supports investigating bytecode generation as a source of early writes. It does not show that those writes caused host page-outs.

An independent worker job verified that the bundle directory name matched the job's first claim. The child received neither the attempt flag nor the fencing token, and the read-only client found no live coordinator connection. A completed receipt confirmed attempt one and fence one after exit. The directory name alone cannot establish an active reservation. The startup check still requires live launch metadata. No worker was restarted.

## What the checkpoint requires

The [header probe](../../../scripts/bench_lib/qwen4_layout.py) verified the pinned index and config and read 456,741 bytes of shard headers including length prefixes. The reports matched on replay. Shards 1 and 2 contributed no tensors to the main lazy load with embeddings mapped separately and multi-token prediction disabled. Mapped tables have their own lifetime. The model’s 40 layers span two, three and four files in groups of 10, 29 and one. The index and headers agree for layers 0, 9, 17, 18 and 39. Both 17 and 18 complete on shard five.

| Quantity | Logical bytes | Meaning |
|---|---:|---|
| Selected tensors | 16,676,699,392 | Sum of newly selected tensor bytes, counted once |
| Largest staged dictionary | 6,509,678,592 | Previously unfinished tensors plus new lazy references on shard five |
| Largest evaluated partial set | 1,546,856,512 | Evaluated tensors still awaiting completion, on shard four |

The predictor yields 71 partial evaluations, 42 component completions and one head operation. These are predictions from headers. The last two byte counts describe subsets of selected tensors. Neither measures extra physical memory. Reordering loads has no demonstrated peak saving here.

## Requirements before a new load

1. Confirm the M5 still runs the verified worker and can stay quiet. Recheck launch proof after a service change. Keep the live child checks for every run.
2. Run a whole new A–B–B–A block with one source, interpreter, checkpoint, host, limits and staging policy. Set worker retries and contention reruns to zero. Preserve the recorded workload and host settings. Keep M4 Pro independent. Its host was externally busy and its checkpoint differs.
3. Check each initial and post-residency VM reading within half a percent of host capacity between paired arms. This diagnostic tolerance was fixed before the trials. Also require overlapping observed ranges, matching shard residency, initial I/O and read deltas, both write reductions and complete clean telemetry. The startup child must fall within the repeated B ranges. Independent review must document a material reason to expect less pressure before creating a record with [freeze_admission](../../../scripts/bench_lib/qwen4_admission.py). The implementation currently supports bytecode suppression only. A different intervention requires separate review and tests.
4. Only then pass the record and its SHA-256 to `--probe startup --sample-residency --admission FILE --admission-digest HEX` in a strict job. Check measured load, synchronization, close, process exit and lock release. Reject any invalid boundary. Keep the production loader and dispatch settings unchanged.

## Qualification remains pending

The M5 oQ3e tokenizer reproduced the [frozen inputs](action-inputs.json) byte for byte at requested B=1, 2, 4, 6, 8 and 16. All 16 expected answers were reachable under their grammars. Qwen4 preflight refused B=16 at all five simulated host sizes. No request was admitted or generated in this investigation. Run supported smaller models separately for B>8. Both comparison runners refused all three incomplete historical reports, and the replay reproduced 160 ordered scores.

After clean startup, establish B=1 extraction and exact tool behavior, review the 16 development cases individually, then expand admitted widths. Compare E8 and L5 on the same Q4 source. Keep native oQ3e separate. Require at most one percentage point of loss for each capability, zero critical substitutions and at least 90% of baseline correct work per second on every repeat for the memory objective. Rank speed and memory separately for each workload and observed batch. Apply one worst valid full-job peak to every fitting decimal bucket at 80% and report 78% separately. All ten decisions remain open.
