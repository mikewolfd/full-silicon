# fast-worker

Zero-dependency, hardware-aware multi-machine job queue for [`Full Silicon`](https://github.com/mikewolfd/full-silicon). Manages separate GPU, CPU, and ANE queues across 1-to-N Apple Silicon (`M4` / `M5+`) and Linux (`x86_64` / `ARM64`) machines with active sub-2ms host burden & Row-61 quiescence monitoring, verified OS core-tier placement, dynamic per-job/queue/node knobs, bounded HTTP workspace bundle sync, and non-blocking compatibility with legacy `fcntl.flock` GPU lockfiles.

Runs 100% locally over loopback or LAN/Tailscale/SSH-tunnels using Python 3.12+ stdlib only (`sqlite3` WAL, `ThreadingHTTPServer`, `urllib.request`, `ctypes`, `fcntl`, `tarfile`)—zero external broker daemons, zero `mlx`, zero `numpy`, and `< 10 ms` bare import latency.

## Requirements

- **Supported:** Python 3.12+ on macOS Apple Silicon (`M1–M5+`, verified on 48 GB M4 Pro macOS 26.6 and 24 GB Base M5) and Linux (`x86_64` / `ARM64`, MLX-free).
- **Runtime dependencies:** None (pure Python stdlib).

## Local batch residency

`FAST_WORKER_LOCAL_RESIDENT_SEC` controls how long the agent may keep one verified Gemma 4 batch process idle. The default is zero. Set a positive interval up to 600 seconds on a dedicated local agent with a matching coordinator. The gateway also needs `--batch-resident`, durable local storage and `--batch-executor fast-worker`. See the [gateway instructions](../../README.md#reuse-a-local-batch-model-across-jobs).

Only local, node-pinned, single-attempt GPU jobs with the same gateway scope, verified model, owner and placement can reuse a process. There is no network listener. The agent sends each claim over an inherited socket and revokes its proof when execution ends. A watchdog stops generation if the agent loses contact or the acknowledged lease expires. Idle memory is reported as `resident_mem_gb`. Strict reservations, other GPU work, pressure, waiting legacy jobs, interactive load requests and shutdown can end the idle period early.

Use the individual job receipt for timing and reuse evidence. The per-job log records status only. The long-lived child's raw output is discarded to prevent sending later output under an earlier job ID.

## Quickstart

### Single-machine zero-config

On a single Mac or Linux host, `fast-worker run` and `fast-worker submit` automatically start a local loopback daemon (race-safe via `bootstrap.lock`, `0600` bearer token, SQLite WAL under `$XDG_STATE_HOME/fast-worker` or `$HOME/.local/state/fast-worker`):

```bash
# Install editable (works on both Apple Silicon macOS and MLX-free Linux)
pip install -e packages/fast-worker
# Or inside the full-silicon workspace:
uv sync --extra dev
source .venv/bin/activate

# Strict Row-61 benchmark (drains/pauses CPU jobs, verifies 0 external contenders & AGX < 5%; omit --est-sec for est_sec_auto)
fast-worker run --profile bench --quiesce strict --label "medium-2m" -- make bench-medium-2m

# Untimed Metal parity tests (Full Silicon checkout on an Apple Silicon Mac)
fast-worker run --profile gpu -- .venv/bin/python -m pytest -q packages/fast-shared/tests/test_gdn_chunkwise_wy_hw.py

# Core- and UMA-budgeted CPU job (never waits on the GPU lock; auto-injects OMP/OPENBLAS/MKL thread caps)
fast-worker run --profile cpu --cpu-cores 2 --pausable -- .venv/bin/python -m pytest -q packages/fast-worker/tests

# Strictly read-only inspection (never auto-starts a daemon or writes files)
fast-worker status --why                # Shows ETAs, overruns, live last_log_line, & external flock PID/cmd
fast-worker stats --since 24h           # Job wait/run percentiles, block reasons, and node idle/busy rollups
fast-worker nodes
fast-worker queues
fast-worker job-states --json --wait-ms 2000 "$JOB_ID" "$OTHER_JOB_ID"
fast-worker history --json --limit 50  # Pass next_cursor to --before for the next page

# Multi-agent async workflows (idempotent submit, attach/wait, receipts, and state GC)
fast-worker submit --profile express --tag hw-check --dedupe-key hw-check-1 -- make hw-check
fast-worker wait --tag hw-check --json  # Return the job result
fast-worker gc --older-than 7d --dry-run  # Preview eligible jobs, logs, and bundles
fast-worker gc --vacuum                   # Safe opt-in idle SQLite VACUUM (requires 0 active jobs & >= 3x DB free disk)

# Live knob tuning without restarting daemons
fast-worker submit --low-priority -- <cmd>  # Intentional priority=10 (silences --priority > 0 warning)
fast-worker tune "${JOB_ID:?set JOB_ID}" --priority -5 --est-sec 30
fast-worker queues set cpu --max-concurrent 4 --coexec-cpu-during-gpu-prefill 2
fast-worker nodes set "${NODE_ID:?set NODE_ID}" --drain --min-free-swap-mb 1024
fast-worker nodes set "${NODE_ID:?set NODE_ID}" --strict-reserve-max-idle-sec 120 --strict-reserve-yield-sec 120 --strict-reserve-yield-max-est-sec 120
```

### Watching jobs and reading history

Use `job-states` for 1–256 known IDs. The authenticated read-only endpoint
`POST /v1/jobs/states` accepts `job_ids` and an optional `wait_ms` from 0 to 5000.
It returns a fresh snapshot after a committed state change or timeout. Terminal
and missing IDs return immediately. Only a successful response can establish
that an ID is missing. Each failure summary contains at most 512 characters.

Use `history` (`GET /v1/jobs/history`) for indexed pages of 1–200 summaries,
newest first. Each cursor records the last timestamp and job ID, so deleting
the boundary job does not skip the next page. Use `receipt` and `logs` for
details on a specific job, and `status --owner <owner>` or
`status --owner-prefix <prefix>` (both indexed on `idx_jobs_owner_state`,
mutually exclusive) for single-owner or run-scoped active-job lookups. Avoid polling
`status --all` (`include_terminal=1`): it serializes full `spec_json` and
`receipt_json` payloads and is server-capped at 500 terminal rows (active-only
`status` is capped at 10,000; `limit=0` maps to the cap).

Background GC (`run_disk_gc`) automatically prunes expired logs, artifacts,
bundles, stat rollups, and terminal job rows older than `retention_days` or
above `max_terminal_jobs` (default `3000`, always respecting a 5-minute safety
grace window on freshly completed rows), compacts aged terminal payloads older
than `compact_terminal_after_sec` (default `24h`, stripping oversized `> 8 KB`
inline `cmd`/`env` blobs and `contender_samples` while preserving full
`history`/`stats`/`est_sec_auto` parity), and triggers non-blocking
`PRAGMA wal_checkpoint(PASSIVE)` plus bounded `incremental_vacuum` on
`auto_vacuum=INCREMENTAL` databases. To reclaim legacy `auto_vacuum=NONE`
freelist pages on demand, run `fast-worker gc --vacuum` (or
`POST /v1/gc {"vacuum": true}`): it fails closed with `409 Conflict` if any
active job exists or free disk space is `< 3x` the database+WAL+SHM size, and
otherwise checkpoints WAL, migrates `auto_vacuum` to `INCREMENTAL`, and runs
`VACUUM`. Both the
coordinator (`CoordinatorServer.start()`) and generated `launchd`/`systemd`
service definitions raise the soft open-file limit (`NumberOfFiles` /
`LimitNOFILE`) to `8192` so macOS `launchd`'s default `256` FD cap does not
starve SQLite or HTTP handlers under load. SQLite access retries transient
`SQLITE_PROTOCOL` (code 15, locking protocol) alongside `BUSY`/`LOCKED` under
a 12-second wall-clock budget, and HTTP request handlers deterministically
close thread-local SQLite connections (`close_thread_connection()`) and read
cursors on finish to prevent WAL snapshot/FD accumulation.

The coordinator holds `coordinator.lock` for its entire lifetime, including
when it uses a different port or disables discovery. Leave the lock file in
place. An unavailable coordinator with a held lock or live recorded PID blocks
automatic replacement. Before upgrading from a version without this lock,
confirm that old coordinators using the same state directory have exited.
A stale live PID requires checking which process owns it before repairing discovery.

### Multi-machine lab mode

Run the following commands in separate terminals, from a Full Silicon checkout on each machine with its virtual environment activated. Set `COORD_HOST` to the coordinator's LAN or Tailscale IP on each host. Each host needs the same bearer token in `$HOME/.config/fast-worker/token`. Pass the file path with `--token-file` to keep the token out of process listings.

```bash
# Coordinator
fast-worker up --bind "${COORD_HOST:?set COORD_HOST}" --port 7842 \
  --token-file "$HOME/.config/fast-worker/token" --base-repo-dir "$PWD"

# Remote worker
fast-worker agent --coordinator "http://${COORD_HOST:?set COORD_HOST}:7842" \
  --token-file "$HOME/.config/fast-worker/token" --base-repo-dir "$PWD"

# Submit a hardware report to a NAX-capable worker using the bundled source
fast-worker run --url "http://${COORD_HOST:?set COORD_HOST}:7842" \
  --token-file "$HOME/.config/fast-worker/token" --profile express --require has_nax=true \
  --sync bundle --cwd packages/fast-shared/src --bundle-include 'fast_shared/*.py' \
  -- .venv/bin/python -m fast_shared.hw_check --json
```

To preview a launchd or systemd agent configuration, run `fast-worker install-service --role agent --print` with the same coordinator URL and token-file options.

The bundle carries the Python source; when `--bundle-include` selects files under `packages/<pkg>/src/`, transitive sibling workspace dependencies declared in `packages/*/pyproject.toml` have their `src/` and `pyproject.toml` auto-included under normal excludes. Under `--python-mode auto`, the worker rewrites `cmd[0]` (such as `.venv/bin/python`) from its configured base checkout and prepends base-repo `.venv/bin` to `PATH` for shell `-c` wrappers, warning if a shell `-c` script calls a relative `.venv/bin/` path instead of invoking it directly or using the bare tool name. For probes under `scratch/` or `research/`, pass `--include <path_or_glob>` (literal file, directory, single-level `*`, or recursive `**`): it overrides `DEFAULT_BUNDLE_EXCLUDES` and anchored `.gitignore` rules while unconditionally blocking `.git`/`.venv`/`.lake` and secret files/symlinks, and fails fast (`exit 2`) if any `--include` matches 0 files. To retrieve generated output, use `--artifact` and `--artifact-out`.

> **macOS 15+ Local Network Privacy note:** User `LaunchAgents` running raw Python binaries can be blocked by macOS Local Network Privacy (`Errno 65: No route to host`) when targeting RFC1918/LAN `.local` coordinators. For unattended remote Macs, connect over **Tailscale** (recommended), install as a system `/Library/LaunchDaemons/` unit (`UserName` set to your user), or run `fast-worker agent` inside an attributed Terminal/`tmux` session.

### Automatic between-job release rollouts (`--auto-update`)

To roll out new `fast-worker` builds across nodes without interrupting active jobs, stage each release in its own directory behind a stable symlink (for example `$HOME/.local/share/fast-worker/releases/current -> rel-<version>`), launch daemons through the symlinked venv, and enable `--auto-update` (or `FAST_WORKER_AUTO_UPDATE=1`):

```bash
# Launch through the stable symlink so os.execve traverses the updated target
"$HOME/.local/share/fast-worker/releases/current/.venv/bin/python" -IB -m fast_worker.cli up \
  --auto-update --auto-update-interval 5 \
  --bind "${COORD_HOST:?set COORD_HOST}" --port 7842 \
  --token-file "$HOME/.config/fast-worker/token"

# Stage a new release directory, then flip the symlink atomically
ln -sfn "$HOME/.local/share/fast-worker/releases/rel-new" \
  "$HOME/.local/share/fast-worker/releases/current"
```

Supported on `up`, `agent`, `serve`/`coordinator`, and `install-service` (with optional `--release-link PATH` and `FAST_WORKER_AUTO_UPDATE_INTERVAL`). When the watched target changes, the daemon runs a bounded isolated probe (`-IB`) through the symlinked launcher before acting—ignoring half-staged or broken releases with a rate-limited warning—then locally stops claiming new work on that node (never interrupting running jobs or freezing other nodes), re-execs in-place via `os.execve` (preserving Python interpreter flags such as `-I`, `-B`, `-S`, `-E`, `-O`) as soon as active local work reaches `0`, and resumes immediately on the new release. Reverting the symlink before re-exec cancels the drain. Remote agents retry transient connection and `5xx` errors in `complete_job` over a bounded backoff window so completions survive brief coordinator restarts without losing leases.

## Profiles & Dynamic Knobs

All per-job, per-queue, and per-node knobs are persisted in SQLite WAL and adjustable at submit time or live at runtime:

| Profile | Queue | `workload_class` | `quiesce` | `core_tier` | `mem_gb` / `min_free_mem_gb` | Default Behavior |
| --- | --- | --- | --- | --- | --- | --- |
| **`bench`** | `gpu` | `gpu_decode` | `headroom` | `perf` | `5.5` / `5.5` | Reserves the GPU slot, symmetrically isolates against active managed CPU and `mem_heavy` jobs (cooperatively pausing `--pausable` untimed CPU jobs via `SIGSTOP`/`SIGCONT`), and checks measured idle CPU capacity against the requested cores and threads (fits 8 GB Two-Cap: `5.5 GiB = 5.91 GB <= 6.18 GB` wired / `6.24 GB` decimal 78%). Enables DVFS prewarm. |
| **`gpu`** | `gpu` | `gpu_decode` | `soft` | `perf` | `6.0` / `4.0` | Exclusive GPU slot + non-blocking legacy `flock`; blocks new CPU/mem-heavy admissions during `gpu_decode`/`gpu_train` (`coexec_cpu_during_gpu_decode=0`), allows bounded `demotable` CPU overlap during `gpu_prefill` (demoted PGID-wide via `taskpolicy -b/-B -p`). |
| **`express`** | `gpu` | `gpu_decode` | `none` | `perf` | `4.0` / `2.0` | Short GPU unit tests (`est_sec=20s`, hard `60s` wall timeout) that jump ahead via SJF without camping on the GPU. |
| **`cpu`** | `cpu` | `cpu_compute` | `none` | `auto` | `2.0` / `2.0` | Concurrent core- & UMA-budgeted pool (zero GPU lock); auto-injects `OMP`/`OPENBLAS`/`VECLIB`/`MKL`/`NUMEXPR_NUM_THREADS`; `demotable=True` by default, opt-in `--pausable`. |
| **`mem-heavy`** | `mem` | `mem_heavy` | `none` | `auto` | `6.0` / `2.0` | Memory-heavy CPU builds (`lake build` / `lean`, C++): `max_concurrent=1`, zero GPU lock, `min_free_swap_mb=2048`, blocked during GPU decode / strict bench. |
| **`ane`** | `ane` | `ane_light` | `none` | `auto` | `1.0` / `2.0` | Lightweight ANE jobs (`<= 1 GiB`) may co-run alongside non-bench GPU jobs while node UMA stays `<= 0.78 * host_mem_gb`; set `--timeout-sec >= 180` for first-run Core ML compilation. |

- **Scheduling (`BoPFAgedSJFPolicy`):** Non-clamping hyperbolic aging `max(1.0, est_sec) / (1 + waited / aging_half_life_sec)` prevents the FIFO collapse caused by `max(0, est - α·wait)`. Persisted per-job `jumps_suffered` (incremented strictly for same-queue, eligible waiters on the claiming node) guarantees anti-starvation promotion at `max_jumps` (default `4`) or `max_wait_sec`—including cross-priority promotion from `priority >= 1` into `0` while keeping urgent `priority < 0` able to preempt. Priority follows Unix `nice` (`< 0` urgent, `0` normal, `> 0` lower): passing explicit `--priority > 0` warns on `stderr` (leaving `--json` stdout clean) unless confirmed with `--low-priority`. Omitted `--est-sec` auto-calibrates from rolling median active duration in SQLite keyed by `(label, chip_family)` (falling back to a sanitized command signature when `--label` is omitted and `>= 2` unlabeled runs exist); explicit `--est-sec` declarations that historically overrun by `> 5×` (`> max(60s, 5×est)`) also auto-calibrate (capped by `--timeout-sec`), flag `est_sec_overrun` warnings on receipts, and allow `express` probes to cooperatively pause overrunning `--gpu-pausable` jobs. Default wall-clock overrun caps (`max(3*est_sec, est_sec+600)`, opt-out via `--unbounded`) plus optional `--stall-timeout-sec` catch runaway or hung jobs early.
- **DAG chaining, preflight & retries:** Chain stages natively with `--depends-on <job_id>` and `--on-dep-fail cancel|run`, fail fast outside GPU/ANE locks via `--preflight "<cmd>"`, deduplicate retries with `--dedupe-key`, and auto-discover cached Hugging Face / local weights on boot for `--prefer has_weights=...`. Default `node_id` uses an opaque leak-safe chip slug (`m4pro-48g-<short-hash>`) unless `--node-id` is set explicitly. Leases use monotonic `fencing_token`s (`409 FencingAbortError` immediately kills stale woken process groups), and `retry_on_lease_loss` defaults to `False`.
- **Liveness ticks, unbuffered output & terminal receipts:** While a job runs, the executor appends `[fw-tick] elapsed=<s> idle=<s> rss_mib=<MiB> [fp_mib=<MiB>] cpu_pct=<%>` to the job log every 60 s, so a quiet job that is still working can be told apart from a hung one. `idle` is the time since the child last wrote output. `rss_mib` is the resident memory of the job's process tree; on macOS, `fp_mib` is also reported from the same `proc_pid_rusage` call (`ri_phys_footprint`), which captures unified-memory GPU Metal allocations missed by `rss_mib`. `cpu_pct` is average CPU use since the previous tick, where 100 means one busy core. A tick also shows `paused=1` while the job is paused. The executor gathers these figures natively (`libproc` on macOS, `/proc` on Linux) without starting any extra processes. Ticks are not counted as job output: they do not advance `last_output_at`, they do not change the `last=` line, and they do not reset `--stall-timeout-sec`, so a silent job is still killed when it stalls. Use `--tick-sec N` on `submit` or `run` to change the interval for one job (`0` turns ticks off). Set `FAST_WORKER_TICK_SEC` in the daemon's environment to change the default for every job. The executor also sets `PYTHONUNBUFFERED=1` for every job, so Python output reaches the log right away instead of sitting in a buffer until the job exits. If the job's own environment sets `PYTHONUNBUFFERED` to any value, including `0` or an empty string, that value is used instead. On every terminal outcome (succeeded, failed, timed out, stalled, memory-limited, or cancelled), the worker records `receipt.extra["termination_trigger"]` (preserved across terminal receipt compaction) and appends one single-line `[fw-receipt] state=... exit_code=... trigger=... wall_s=... peak_mib=... swap_mib=... artifacts=...` summary to the job log without altering `last_output_at` or `last_log_line`. `--stall-timeout-sec` remains opt-in (default unset) so long silent GPU sweeps and Lean builds are never killed unexpectedly.

When a job is blocked, start with `fast-worker status --why`. Use `fast-worker nodes why <node_id>` to identify an external lock holder. If a job can run on another matching node, `fast-worker tune <job_id> --relax-node-pin` releases its hard pin. Use `queues set` or `nodes set` to adjust live limits and `restart --when-idle` to pick up new daemon code.

Strict benchmarks evict registered servers using `POST /v1/lifecycle/evict` and check that `lifecycle.state` reaches `UNLOADED`. Register each server with `--evict-server` on its worker. For a four-thread GPU or exclusive-slot benchmark, use `fast-worker run --profile bench --cpu-cores 4 -- COMMAND`. A background process using one core can coexist with the benchmark when four cores of capacity are available. For memory-bandwidth-sensitive CPU benchmarks (such as multi-threaded retrieval) that can share remaining CPU cores with unrelated CPU tasks without reserving the GPU lock, use `fast-worker run --profile cpu --quiesce headroom --cpu-cores 4 -- COMMAND`. Both `--profile bench` and `--profile cpu --quiesce headroom` require measured idle CPU cores for the requested threads, healthy thermal/CLTM/memory pressure, no active managed GPU job, and external GPU utilization below `5%` at admission and pre-spawn—avoiding known-invalid `external_agx_start` launches while still recording any mid-run external GPU spike (`midrun_external_agx`) in the receipt. Because shared UMA DRAM traffic from concurrent CPU workloads still slows GPU decode by `+14.5%` on M4 Pro and `+38.5%` on Base M5 even under Background QoS (`taskpolicy -b` / `PRIO_DARWIN_BG`, and up to `+93–100%` for un-demoted CPU or non-demotable `mem_heavy` jobs), `coexec_cpu_during_gpu_decode=0` and symmetric `headroom` GPU bench admission are enforced in both arrival orders: active non-pausable CPU or `mem_heavy` jobs block incoming `headroom` GPU benchmarks (`headroom_active_cpu` / `headroom_active_mem_heavy`), while active untimed `--pausable` CPU jobs are cooperatively paused via `SIGSTOP` and auto-resumed via `SIGCONT` once the benchmark finishes. Untimed `--profile gpu`, `--profile express`, and `--profile cpu` workloads keep their existing behavior unchanged. The worker accounts for outstanding claims and checks pressure and co-execution limits. See `status --why` for the reason a job is waiting.

To investigate an unusual result, repeat the benchmark with `--quiesce strict`. This reserves the node and checks for external contenders. For paired ABBA comparisons on an active workstation, use `--quiesce paired` (alias `--quiesce abba`), which requires idle managed slots, cool GPU CLTM, idle external AGX (`< 5%`), zero swap growth, and CPU headroom while tolerating steady background desktop noise. Both `headroom` and `paired` re-check throttling and headroom right before spawn (yielding cleanly on spikes), and every receipt records a graduated `timing_grade` (`clean`, `mild_noise`, `throttled`, `contended`) and `launch_assessment` (plus `paired_valid` for `paired` runs); `headroom` and `paired` runs remain ineligible for a quiet-host Row-61 receipt. When desktop compositors hold `>= 5%` idle AGX utilization with zero named compute contenders (`external_contenders == 0`) and no external flock, `headroom`/`paired` jobs admit after a bounded wait (`900s` default; tune per node with `fast-worker nodes set <node_id> --max-headroom-agx-wait-sec N` or disable via `--clear-max-headroom-agx-wait-sec`, preserved across agent restarts) with explicit degraded receipt caveats (`quiesce_degraded=True`, `valid_row61=False`, `headroom=False`, `paired_valid=False`), while `QuiesceMode.STRICT` remains fail-closed. When a blocked strict reservation or `strict_settling` hold sits idle for `>= strict_reserve_max_idle_sec` (`120s` default; tune via `nodes set --strict-reserve-max-idle-sec / --strict-reserve-yield-sec / --strict-reserve-yield-max-est-sec`), it yields into a bounded cooldown so short non-strict jobs (`est_sec <= 120s`) drain without weakening `QuiesceMode.STRICT` zero-contention guarantees. Receipts also gate `valid_row61`, `paired_valid`, `headroom`, and `stats` `swap_nonzero_count` symmetrically on `vm_swapouts_delta > 0` so concurrent frees (`swap_delta_mib <= 0`) cannot mask active VM swapouts.

### Cluster Routing, Memory Sizing & Estimates

- **Pure-CPU tests -> `--sync bundle`, omit chip/GPU pins:** Default `--sync none` auto-pins jobs (without `--require`/`--any-node`) to the submitting host, stalling pure-CPU tests behind M4 Pro GPU queues with heavy pause churn while M5 sits idle. Pass `--sync bundle` without chip/GPU selectors on package-scoped pure-CPU `pytest` suites and bundle-safe targets (e.g., `packages/fast-worker/tests`, `packages/fast-agent/tests`, `make spill-guard`) so CPU jobs spill cleanly onto any idle node; keep repo-wide targets that read `research/` (such as `make test-cpu` and `make guard`) local because default bundles exclude `research/` to stay under the 40 MiB cap.
- **`< 18 GiB` strict / ABBA timing benchmarks -> prefer M5:** Shared interactive desktop hosts (M4 Pro running `Chrome`, IDE `language_server`, local builds) contend with strict and paired timing runs, whereas M5 is a quiet lab node (`~87%` clean/mild GPU receipts). Route `< 18 GiB` timed benchmarks via `--sync bundle --prefer chip=M5` (or `--sync bundle --require gpu_family=Apple10` for M5-specific checks); reserve M4 Pro (`--require chip='M4 Pro'` / `--require gpu_family=Apple9`) for `> 18 GiB` models, Apple9-specific verification, or untimed accuracy/parity checks.
- **`lake build` / `lean` verification -> always `--profile mem-heavy`:** Never run Lean builds in bare local shells, where parallel compilation spikes near `1000%` CPU and invalidates concurrent M4 Pro GPU benchmarks.
- **Realistic `--mem-gb`, auto `--est-sec`, and ANE compile timeouts:** Override the `5.5–6.0 GiB` GPU/bench defaults with realistic `--mem-gb` on large models (`26B` `>= 20–24`, `31B` `>= 32–36`) so co-scheduling cannot trigger swap storms and timeouts. Omit wild hardcoded `--est-sec` guesses so `est_sec_auto` calibrates from history without distorting Aged-SJF ordering. Pass `--timeout-sec >= 180` on `--profile ane` / Core ML jobs to cover first-run Core ML compilation.

### Pausable vs. non-pausable CPU checks

`--pausable` lets strict benchmark drains and timed `headroom` GPU benchmarks `SIGSTOP`/`SIGCONT` a running untimed CPU job instead of waiting for it to finish, which improves throughput for untimed builds and sweeps. `fast-worker` freezes its own wall-clock timeout (`--timeout-sec` or the default overrun cap) while the job is `SIGSTOP`-paused (up to a cumulative pause safety cap of `max(3600s, 4× timeout_sec)`), so scheduler pauses do not kill healthy jobs on tight worker deadlines. However, `SIGSTOP` still cannot freeze wall clocks (`date +%s`, `time.time()`) inside child processes, so repeated pauses can still trip a child's internal timeout (reported as `state=failed`, `failure_reason=exit_code_<N>`, with `paused_sec > 0` and reduced `exec_duration_sec`).

For deadline-sensitive CPU checks or integration gates with internal wall-clock limits, **omit `--pausable`** (the default for `--profile cpu`) or pass `--no-pausable` explicitly:

```bash
fast-worker run --profile cpu --no-pausable --cpu-cores 4 -- <command>
```

**Waiting tradeoff:** A non-pausable CPU job waits in the queue whenever a strict benchmark holds a reservation or exclusive slot, and once admitted it is never suspended by the scheduler (incoming strict drains wait for it to finish instead of pausing it). For pausable jobs, worker wall-clock timeout freezes while paused (up to the cumulative pause safety cap), while child internal wall-clock timers continue running; pass `--unbounded` only if active runtime itself is open-ended.

### Cooperative MLX GPU pausing (`--gpu-pausable`)

For long, untimed MLX GPU training or validation jobs (never timed `bench` / `headroom` / `paired` / `strict` jobs), pass `--gpu-pausable` so `fast-worker` can transparently pause and resume the job without modifying user scripts and without unsafe `SIGSTOP`:

```bash
fast-worker submit --profile gpu --gpu-pausable -- .venv/bin/python train.py
fast-worker pause <job_id>
fast-worker resume <job_id>
```

When paused (manually or automatically when a higher-priority/express GPU job arrives), a pure-stdlib `sitecustomize` hook drains Metal (`mx.synchronize()`), frees dead allocator cache (`mx.clear_cache()`), drops `mx.set_wired_limit(0)`, demotes to `PRIO_DARWIN_BG`, and marks unwired `VM_MEMORY_IOACCELERATOR` regions `MADV_DONTNEED` (`Inactive` on macOS — lossless) so XNU compresses/pages live tensors only if another job needs the RAM. `fast-worker` releases the GPU slot and legacy `flock` (keeping `FAST_WORKER_GPU_PROOF` intact), freezes the job's timeout clock while paused, lets the interrupting GPU job run, and seamlessly resumes once the GPU is free.

### Native Bonjour LAN discovery (`_fast-worker._tcp`)

On macOS, a coordinator bound to a LAN interface advertises `_fast-worker._tcp` automatically via `mDNSResponder` (toggle with `--bonjour` / `--no-bonjour`; TXT records carry only `node_id`, `ver`, `proto` — never tokens):

```bash
fast-worker discover
fast-worker agent --coordinator bonjour://<coordinator-node-id> --token-file ...
```

Static LAN URLs keep automatic failover off by default; opt in with `--bonjour-fallback` (requires a pinned `node_id`, a single unambiguous responder, and forbids `https://` → `http://` downgrades).

## Active Burden Monitoring, Placement & Legacy Interop

- **Sub-2ms Zero-Sudo Telemetry & Kernel Push (`fast_worker.telemetry`):**
  - **macOS:** `ctypes` `sysctlbyname("vm.swapusage")` (`~0.025 ms`), Mach `host_statistics64`, `libproc.proc_listpgrppids` & `proc_pid_rusage(RUSAGE_INFO_V6)`, `NSProcessInfo.thermalState`, IOKit `AGXAccelerator.PerformanceStatistics`, driver-filtered `libIOReport` (`GPUPH`, `GPU_CLTM`, `GPU Energy`), plus event-driven `kqueue` `EVFILT_MEMORYSTATUS` and `notify_register_file_descriptor("com.apple.system.thermalpressurelevel")` push notifications for `< 1 ms` reaction to memory/thermal pressure.
  - **Linux:** Pure `/proc/meminfo`, `/proc/stat`, `/proc/<pid>/status`, cgroup v2/v1 CPU quota detection, and optional `nvidia-smi`.
  - **6-state burden machine:** `idle`, `busy_managed`, `reserving_strict`, `contended_external`, `pressured` (soft backpressure blocks `priority >= 0`, CPU, and strict jobs while allowing explicit urgent `priority < 0` GPU/ANE overrides; critical VM/thermal pressure blocks all claims), and `draining`.
- **Verified OS Core-Tier Placement & Memory Watchdog (`placement.py`, `executor.py`, `sync.py`):**
  - **macOS:** `core_tier=perf` (default QoS, omitting `-c`), `utility` (`taskpolicy -c utility`, avoiding `IOPOL_THROTTLE` disk stalls), `eff` (`taskpolicy -c background` strictly gated on `eff_cores > 0`; falls back cleanly to `-c utility` + `nice +10` on E-coreless M5 Pro/Max), `bg` (`taskpolicy -b`), zero-subprocess live PGID demotion/re-promotion (`setpriority(PRIO_DARWIN_PROCESS, pid, PRIO_DARWIN_BG/0)` with `taskpolicy` fallback), `setiopolicy_np` disk throttling, in-process `IOPMAssertionCreateWithName` sleep assertions (with `caffeinate` fallback), `kqueue` `KQ_FILTER_PROC`/`KQ_NOTE_EXIT` instant exit detection, direct APFS `clonefile(2)` + `F_NOCACHE` for large artifact reads, and a PGID `phys_footprint` watchdog that catches grandchildren missed by `taskpolicy -m -P kill` (exiting `137` / `mem_limit_exceeded`).
  - **Linux:** Disjoint logical core slices via `CoreSetAllocator` + `os.sched_setaffinity`, `os.nice`, optional `ionice`, and optional `systemd-run --user --scope`.
  - **Clean teardown:** Every job runs in its own session (`start_new_session=True`), shuts down via `SIGCONT` + `SIGTERM` -> grace -> `SIGKILL` across the entire PGID (`os.killpg`) until fully reaped, and releases `LegacyFlockGuard` strictly *after* all grandchildren exit.
- **Legacy `fast-gpu-queue` compatibility:** `fast-worker` acquires `/tmp/m4_gpu_validation.lock` (or `/tmp/m5_gpu_validation.lock` on M5) via non-blocking `flock` (reporting external holder PID/command in `status --why` and releasing the lease cleanly without burning retries if an external script holds it) and exports `FAST_SILICON_GPU_LOCK_HELD_PATH`, `FAST_SILICON_GPU_LOCK_HELD=1`, `TMPDIR=/private/tmp`, `NO_PROXY=127.0.0.1,localhost`, `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`, and M4-scoped `M4_GPU_LOCK_HELD=1`. `fast-gpu-queue` CLI callers now delegate to `fast-worker` **by default** (`FAST_WORKER_DELEGATE=0` opts out, with automatic fail-soft fallback if `fast-worker` is unavailable).

## Extension Protocols & Tests

Five small `typing.Protocol` interfaces make `fast-worker` straightforward to extend without framework overhead: `CoordinatorClient` (`protocol.py`), `SchedulingPolicy` (`scheduler.py`), `TelemetryProbe` (`telemetry.py`), `PlacementBackend` (`placement.py`), `WorkspaceSyncer` (`sync.py`), and `ServerEvictionHook` (`eviction.py`).

```bash
# Run the full pure-stdlib CPU test suite (zero MLX required)
fast-worker run --profile cpu --pausable -- .venv/bin/python -m pytest -v packages/fast-worker/tests
```

## License

Code is [MIT licensed](../../LICENSE).
