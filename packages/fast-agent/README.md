# fast-agent

Zero-dependency, warm-lane, beacon-gated multi-agent DAG runner for [`Full Silicon`](https://github.com/mikewolfd/fast-silicon). Orchestrates parallel agent pipelines across Codex CLI (`codex`), Claude Code (`claude`), and deterministic shell/Python commands using Python 3.12+ stdlib only—zero `mlx`, zero `numpy`, zero third-party packages, and `< 10 ms` bare import latency.

## Why `fast-agent` Exists (Lessons Baked Into the Design)

Built directly from operational lessons running multi-wave ML experiment DAGs across local and remote Macs:

1. **Warm sessions.** Each lane can reuse a provider conversation across nodes. On a fast failure to open a saved session, the runner can retry cold with the full prompt and skills.
2. **Planning ahead.** A read-only planner can start once `plan_after` settles. An upstream fix changes the input revision even when the outcome stays the same. The runner refreshes a stale blocking `READY` or `ABORT` plan before using it. A planner error leaves the executor to proceed without a plan.
3. **Independent reviews.** Reviewers use separate sessions and receive the task outputs and the host audit. Provider prompts and logs live in `transcripts/<run-id>/<node>/` outside those outputs. The runner asks reviewers to avoid transcripts. This is a review convention, with no filesystem sandbox. The executor normally fixes issues in its own session. Use `"fix_with": "fixer"` to select a separate fixer. Later rounds use the latest recheck.
4. **Evidence.** A successful provider exit, matching `node_id`, required files, successful checks and the JSON booleans `"hard_invariants_ok": true` and `"negative_controls_passed": true` are required for `PROCEED` under the default policy. Each execution or fix gets its own audit. The runner checks the saved hashes again before review approval, downstream use and resume. Review findings that conflict with a pass, failed processes, missing verdicts and unconfirmed required reruns cannot authorize dependent work.
5. **Loopback-proxy & process-group safety:** Sandboxed agent hosts attach short-lived `HTTPS_PROXY=http://127.0.0.1:<port>` proxies per shell. `fast-agent run` stays in the foreground (let your host background the shell), detects loopback proxies in `doctor`, runs every child in its own process group (`start_new_session=True`), and tears down the full tree via `os.killpg` on timeout. The first `SIGINT`/`SIGTERM`/`SIGHUP` (Ctrl-C, closing the terminal) is an immediate detach-pause: in-flight turns are checkpointed and `fast-agent resume` continues them. A second signal is a hard stop.

## Requirements

- **Python:** 3.12+ on macOS Apple Silicon or Linux (`x86_64` / `ARM64`, MLX-free).
- **Runtime dependencies:** None (pure Python stdlib).
- **Optional external CLIs:** `codex`, `claude`, and/or `fast-worker` (resolved across `PATH` plus common user/version-manager bins such as `$HOME/.local/bin` and `$HOME/.nvm/versions/node/*/bin`).

## Quickstart

```bash
# Install editable (standalone or via workspace `uv sync --extra dev`)
pip install -e packages/fast-agent

# 1. Verify provider binaries and proxy environment
fast-agent doctor

# 2. Scaffold a 2-lane research DAG with pipelined /deep-plan mini-planners
fast-agent init ./my_dag --repo-dir "$PWD" --template research-dag

# 3. Validate schema, skill/prompt paths, and lane-augmented acyclicity
fast-agent validate ./my_dag/dag.json

# 4. A dry run prepares the directory. Mock runs still execute verify_cmd.
fast-agent run ./my_dag/dag.json --dry-run
fast-agent run ./my_dag/dag.json --mock

# 5. Execute the live DAG (foreground — let your host/terminal background the shell)
fast-agent run ./my_dag/dag.json

# 6. Monitor, pause/resume without losing agent context, override a beacon, or stop
fast-agent status ./my_dag/run --watch 2 --fw
fast-agent pause ./my_dag/run                            # graceful: finish current turn, hold next
fast-agent pause ./my_dag/run --lane L1                  # pause only lane L1
fast-agent pause ./my_dag/run --immediate                # checkpoint active session_id mid-turn, killpg, wait
fast-agent pause ./my_dag/run --immediate --detach       # checkpoint mid-turn and exit cleanly (safe for reboot)
fast-agent resume ./my_dag/run                           # wakes live runner OR auto-relaunches detached run warm!
fast-agent beacon set ./my_dag/run S1 KILL --reason "Upstream invariant failed"
fast-agent stop ./my_dag/run                             # finish nothing new; `resume` later re-runs what was cut off
```

## Architecture

Each lane `L_k` owns up to four independent, warm-resumed role sessions by default (planner, executor/self-fixer, reviewer, and optional `/steal` follow-up; five if `"fix_with": "fixer"`):

```text
  plan_after satisfied              all_deps + plan ready             exec terminal
         │                                   │                              │
         ▼                                   ▼                              ▼
  ┌──────────────┐   mini_plan.md     ┌──────────────┐   verdict.json  ┌──────────────┐
  │ P_k (Planner)│ ─────────────────► │ L_k (Exec)   │ ──────────────► │ Host Audit + │
  │  read-only   │  READY / ABORT     │ bypass/edit  │   (no CoT!)     │ R_k (Review) │
  └──────────────┘                    └──────▲───────┘                 └──────┬───────┘
                                             │ fix in the same               │ NEEDS_FIX
                                             │ executor session              ▼
                                             └──────────────────────── recheck by R_k
```

### Survey the checkout once

Run `fast-agent run dag.json --survey` or set `"survey": true` at the top of the manifest. The primary executor (`models.executor`) makes one read-only pass before any tasks start. It maps the source, ownership, constraints and validation commands. Inspect the saved session ID and short map in `<run_dir>/beacons/survey.json`.

Each task that uses the primary executor's provider and model starts a private fork of that survey. Siblings never append to the shared briefing. An executor fixing its own work can resume its child. Other models, commands, planners, reviewers and independent fixers keep their usual sessions. A completed survey is reused on resume. A fresh run starts a new survey. Missing or changed saved briefings stop resume.

Use `--dry-run` to prepare the layout without launching a survey, or `--mock` to exercise the flow with a synthetic briefing. A real survey adds one provider turn before the lanes start. Keep it short. The provider controls caching.

### Start sibling tasks from the same briefing

Use `lanes[].fork_from` to give each executor a private conversation with the same starting history. Prepare a short briefing in a saved Codex or Claude Code session for this checkout. Stop adding turns to it, then use its UUID in the lane. Choose this setting or the initial survey. Omit both for the default rolling conversation.

```json
{"id": "L0", "nodes": ["A", "B"], "fork_from": "12345678-1234-4000-8000-123456789abc"}
```

A and B both inherit the briefing. B never inherits A's later conversation. Multiple lanes can use the same briefing for parallel tasks. A fresh execution retry branches again. With warm resume enabled, an interrupted turn and its own fixes resume that node's child. Planner, reviewer, independent fixer and advisory sessions stay separate. Command nodes need a separate lane.

- Use the same provider and account that saved the briefing. [Codex](https://developers.openai.com/codex/cli/reference/) needs `codex exec fork`. [Claude Code](https://code.claude.com/docs/en/cli-reference) needs `--resume` with `--fork-session`. An unsupported fork fails the attempt. Changing the configured UUID requires a fresh run.
- Each fork copies the saved history at launch. Keep the parent idle. The runner cannot freeze changes made by another client. A large parent still occupies context. Refresh the briefing when the code changes.
- Branches still share the repository and lane files. Use explicit dependencies for shared results. Pass expensive builds or tests to `fast-worker` as usual.
- Keep the model, tools and introductory instructions stable to improve the chance of prompt cache reuse. A new conversation ID proves branching. Only provider-reported cached tokens can show actual reuse. See [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching) and [Claude prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

### Beacon Layout (`<run_dir>/beacons/`)

Every beacon is written atomically (`tmp` + `os.replace`) as a 3-line text file (`<TAG>\n<summary>\nupdated_at=<iso>`) paired with a structured `.beacon.json`:

| File | Closed Tags | Purpose |
| --- | --- | --- |
| `<ID>.plan.beacon` | `WAITING_DEPS`, `PAUSED`, `RUNNING`, `READY`, `ABORT`, `SKIPPED`, `ERROR` | Pipelined `/deep-plan` mini-planner gate |
| `<ID>.beacon` | `WAITING_DEPS`, `READY`, `PAUSED`, `RUNNING`, `PROCEED`, `KILL`, `SKIPPED_UPSTREAM_KILL`, `ERROR`, `STOPPED` | Canonical execution gate read by downstream nodes |
| `<ID>.review.beacon` | `WAITING_EXEC`, `PAUSED`, `RUNNING`, `PASS`, `PASS_WITH_NOTES`, `NEEDS_FIX`, `SKIPPED`, `ERROR` | Async blind reviewer verdict |
| `<ID>.fix.beacon` | `WAITING_REVIEW`, `PAUSED`, `RUNNING`, `FIXED`, `PARTIAL`, `NO_FIX_NEEDED`, `SKIPPED`, `FAILED` | Fix outcome; JSON carries `round` |
| `<ID>.recheck.beacon` | `PAUSED`, `RUNNING`, `PASS`, `PASS_WITH_NOTES`, `NEEDS_FIX`, `ERROR` | Warm recheck after each fix round; JSON carries `round` |
| `<ID>.steal.beacon` | `WAITING`, `PAUSED`, `RUNNING`, `HARVESTED`, `RIND`, `SKIPPED`, `ERROR` | Optional advisory `/steal` follow-up (never gates anything) |
| `<ID>.override.beacon` | `PROCEED`, `KILL`, `ERROR`, `STOPPED` | Manual operator override (`fast-agent beacon set`) |
| `PAUSE_ALL` / `PAUSE_<LANE>` / `PAUSE_IMMEDIATE_*` / `PAUSE_DETACH` | `PAUSED` | Pause sentinels (`fast-agent pause` / `resume`) |
| `STOP_ALL` | `STOP_ALL` | Stop sentinel (`fast-agent stop`); cleared automatically by a fresh `run` |

The runner reads each stage from its beacons. The lock in `runner.lock` prevents a second runner or dry run from taking ownership. Control commands check that the run directory, node and lane exist before writing. A manual override lives in its sidecar. Clearing an override for an unexecuted node leaves it unfinished, ready for resume. If the node finished but the override skipped a required review, clearing it shows `STOPPED` until resume runs that review. The runner keeps the audited result and avoids repeating the command.

**New runs and retries.** A relative `run_dir` is always relative to the manifest. The default is `run/` beside it. The CLI `--run-dir` option resolves relative to the current directory. Use a dedicated output directory per checkout. Starting a fresh run there moves previous managed node files and beacons to `history/`, including those for removed nodes. A fresh executor attempt also moves prior outputs aside. Only a matching warm continuation may use the interrupted turn’s files. A failed execution needs a successful new attempt. A fixer cannot approve its partial output.

**Resume.** Use `fast-agent resume <run_dir> --mock` for mock runs. The runner checks the mode and a digest of the task definitions, prompts, templates, plan and skills before changing the run. A changed task, incompatible backend or old snapshot requires a fresh run. Slot counts and advisory follow-ups may change. An interrupted verifier resumes at verification. The runner archives files the verifier added during the interrupted attempt. After a fix, it also archives unchanged outputs from the previous verification so the check can regenerate them. The verifier must preserve all existing inputs.

### Reviews: Blocking Only Where You Ask

Reviews always run in each lane's own review session, in parallel with the executor, which moves straight on to the lane's next node. A node waits for a review only when it lists that upstream in `wait_review_of`.

- **Blocking (default, `"review_gating": "declared"`):** a node with `wait_review_of: ["E02"]` starts only after E02's review, fix rounds, and rechecks settle, so it reads the final verdict. Use it on expensive gated children.
- **Unresolved or unreviewed fails closed (both modes):** if the review cycle ends with `NEEDS_FIX` still open (the fix failed, wrote no `fix.json`, or was disabled, or the last recheck still says `NEEDS_FIX` or errored), or the review itself failed twice (crash, timeout, or no structured verdict), a `PROCEED` becomes `ERROR` (`[REVIEW UNRESOLVED]`) and started dependents are flagged. A `KILL` stays a `KILL`. Missing structured output never counts as a pass: no review verdict is `ERROR`, no fix status is `FAILED`, no plan verdict is `ERROR`.
- **Repaired upstreams revive skipped work:** when a fix turns an upstream `ERROR`/`KILL` into `PROCEED`, nodes that had been skipped because of it run in a follow-up pass of the same run (and on `--resume`).
- **Fully async (`"concurrency": {"review_gating": "none"}` or `fast-agent run --async-reviews`, kept on resume):** execution can overlap review, including for `wait_review_of` dependencies. New consumers still wait for a fixer that has begun changing those files to finish its audit. Downstream nodes start on the executor's verdict; if a later fix changes an upstream's result or artifacts, every dependent that already started (transitively) is flagged `upstream_invalidated_by` (`!` in `status`), and you decide whether to re-run them. A dependent still queued for a slot re-checks its hard deps before it starts.

### Session Reuse

By default, each lane resumes a warm session per role. With `fork_from`, the executor instead has one child per task. On top of that, the executor's session is reused to fix that executor's own work, and the reviewer's session is reused for the recheck after each fix. Two turns never drive the same session at once (a per-session lock serializes exec and fix without holding a fix slot while waiting; lock acquisition is not guaranteed FIFO). Command nodes have no agent session, so their fixes run in a separate fix session (using the lane's executor model under the default `fix_with`). `"fix_with": "fixer"` restores an independent fixer session (`models.fixer`) that never saw the executor's reasoning.

### Seeing other work

Run `fast-agent status <run_dir> --json` to inspect the current stages and dependencies' results. Use table output with `--watch` or `--fw`. Worker table output covers the coordinator and may include other runs. Use `--fw` from the owning checkout root or pass `--repo-dir <checkout>` to select it explicitly. A missing worker or mismatched checkout returns an error. For a compact human view, open `status.md`. The runner updates it as stages change.

The append-only `events.jsonl` records transitions. Filter by the `run_id` in `dag_manifest.snapshot.json` because a directory can hold events from earlier runs. Skip legacy lines without a run ID when attributing activity. Treat timestamps as the last observed changes. Use the current beacons for scheduling. Keep raw logs and session identifiers out of reviewer prompts.

### Pause, resume and retries

Agent sessions run as direct subprocesses. Submit job scripts explicitly through `fast-agent hw-run`, `fast-worker run`, or `fast-worker submit`. This lets the agent continue communicating while the scheduler controls its jobs.

1. **Graceful pause (`fast-agent pause <run_dir> [--lane L1]`):** Lets the current turn finish cleanly, persists its `session_id`/`thread_id` in `lane_sessions.json`, and holds subsequent turns/nodes in `PAUSED` until `fast-agent resume <run_dir>`.
2. **Immediate pause.** `fast-agent pause <run_dir> --immediate` interrupts the current process group. With `--detach` the runner exits. A compatible saved session receives a continuation prompt. A missing session, disabled warm resume or interrupted command requires starting that turn again.
3. **Resume.** `fast-agent resume <run_dir>` wakes a live runner or relaunches a detached one from its saved manifest. A lane-specific resume releases only that lane. A global hold still applies.
4. **Stop (`fast-agent stop <run_dir>`):** no new turns start and in-flight turns are interrupted; unfinished nodes end `STOPPED` and the run reports `stopped` (not ok). `fast-agent resume` later re-runs them, continuing any turn that was cut off mid-way in its saved session.
5. **CLI exit codes:** `0` = DAG complete with zero exec `ERROR`s and zero invalidated `hard_deps`; `2` = paused/detached cleanly (resumable via `fast-agent resume`); `1` = stopped, incomplete, exec `ERROR`, or a `PROCEED` child whose `hard_deps` later flipped off `PROCEED`.

**Retry policy.** For a transient provider failure or timeout, `max_retries` defaults to one. Each successive retry waits 30, 60, then at most 120 seconds. Reviews and rechecks get at most one retry for a failed or malformed response. Set `max_retries` to zero to disable these retries. A fast failure to open a stale session has a separate single cold fallback. Command nodes have no automatic retries. The runner saves the retry count and deadline across detach and resume. It releases the execution slot during cooldown and rechecks dependencies before another attempt. Silence alone never triggers a retry.

**Job cleanup.** The runner confirms process-group exit and checks the configured worker coordinator for jobs with the exact `FAST_WORKER_OWNER` it supplied to each turn. It cancels unfinished matches on interruption, failure, resume and run completion, and checks again after a retry cooldown. An unconfirmed cancellation leaves a marker in the run directory. A retry, resume or replacement run must confirm cleanup against the original owners before continuing. Prepare dry runs in a new directory so they cannot discard an earlier run's identity. A provider that strips the environment, a job that sets its own owner, a detached process outside the group, or a different coordinator may require manual inspection. Check `fast-worker status --why` before resubmitting anything.

### Role Skills

Each role has two kinds of skills. `"skills"` are preloaded on the role's first (cold) turn, followed by the lane's domain skills; warm turns reuse them. `"lens_skills"` are offered with the one-line description from each SKILL.md, and the agent reads only the ones that fit the node in front of it, then names the lenses it used. Both keys accept paths or bare skill names. Names are searched in `FAST_AGENT_SKILL_PATH`, the manifest's `"skill_dirs"` list, the repo's `.agents/skills/`, then `$HOME/.agents/skills`, `$HOME/.claude/skills`, and `$HOME/.codex/skills`.

| Role | Default when the key is omitted |
| --- | --- |
| Reviewer (and its rechecks) | `lens_skills`: `semi-formal-code-review`, `semi-formal-architecture-review`, `etl-workflow`, `greybeard` (selective) |
| Stealer | `skills`: `steal`, `apple-silicon-ml-optimizer`, `frontier-ml-architect`, `frontier-math-prover` (preloaded) |

Defaults that are not installed are skipped; names you list explicitly must exist. An explicit empty list turns a default off, and a skill listed in `"skills"` is dropped from the lens list. Lane-level role overrides inherit the global role's skills and lenses unless they set their own. `fast-agent validate` prints what each role preloads and offers.

### Optional `/steal` Follow-Ups

`fast-agent run --steal` (or `"steal": true` in the manifest) adds one forensic pass per node after its review and fix settle. The stealer reads the node's frozen artifacts, separates salvageable "juice" from true dead ends ("rind"), may run one CPU-only micro-probe of 60 s or less per failure, and writes `<node>/steal/steal.json` and `steal.md`. At the end of the run, `steal_index.md` rolls up every node's juice, proposed tickets, and registry write-backs.

- **Advisory only.** It never changes a node's exec beacon and nothing waits on it.
- **Which nodes.** `steal.on` picks the exec outcomes to harvest (default `PROCEED`, `KILL`, `ERROR`); a node's `"steal_enabled"` overrides the run default.
- **Tickets and registries.** By default the stealer only proposes tickets; set `"create_tickets": true` to let it run `tk create` after a duplicate check. Registry write-backs are always proposals for a human to approve.
- **Model.** Uses `models.stealer` if set, otherwise the executor's provider and model at `high` effort with a 900 s cap.
- **After the fact.** `fast-agent resume <run_dir> --steal` harvests an already-finished run without re-running or re-reviewing any node. A run launched with `--steal` keeps it on resume. Explicit `--no-steal` disables every node until reenabled.

```json
"steal": {"enabled": true, "on": ["KILL", "ERROR", "PROCEED"], "create_tickets": false, "max_concurrent": 2}
```

## Manifest Schema (`dag.json`)

```json
{
  "name": "example-validation-dag",
  "repo_dir": ".",
  "run_dir": "./run",
  "plan_path": "./plan.md",
  "fix_with": "executor",
  "models": {
    "planner":  {"provider": "claude", "model": "fable",         "effort": "high",   "mode": "read-only", "strict_mcp": true,  "warm_resume": true, "timeout_s": 420},
    "executor": {"provider": "codex",  "model": "gpt-6.3-astra", "effort": "xhigh",  "mode": "bypass",    "warm_resume": true, "disable_mcp_servers": ["playwright"], "timeout_s": 1800},
    "reviewer": {"provider": "claude", "model": "fable",         "effort": "max",    "mode": "read-only", "strict_mcp": true,  "warm_resume": true, "timeout_s": 900,
                 "lens_skills": ["semi-formal-code-review", "semi-formal-architecture-review", "etl-workflow", "greybeard"]},
    "stealer":  {"provider": "claude", "model": "fable",         "effort": "high",   "mode": "bypass",    "strict_mcp": true,  "warm_resume": true, "timeout_s": 900,
                 "skills": ["steal", "apple-silicon-ml-optimizer", "frontier-ml-architect", "frontier-math-prover"]}
  },
  "concurrency": {
    "max_plan": 3, "max_exec": 6, "max_review": 3, "max_fix": 2,
    "max_fix_rounds": 1, "recheck_after_fix": true, "abort_on_plan_abort": true,
    "review_gating": "declared"
  },
  "audit": {
    "forbid_repo_edits": true,
    "allow_git_paths": ["packages/fast-shared/skills/**"],
    "required_artifacts": ["verdict.json"],
    "check_python_syntax": true,
    "fail_closed_on_hard_invariants": true
  },
  "lanes": [
    {"id": "L0", "name": "preflight", "nodes": ["E00", "E01"], "skills": ["packages/fast-shared/skills/apple-silicon-ml-optimizer/SKILL.md"]},
    {"id": "L1", "name": "eval-lane", "nodes": ["E02", "E03"], "skills": ["packages/fast-shared/skills/frontier-ml-architect/SKILL.md"]}
  ],
  "nodes": [
    {"id": "E00", "lane": "L0", "wave": 0, "priority": 30, "title": "Sync check", "prompt_file": "prompts/E00.md", "plan_enabled": false},
    {"id": "E01", "lane": "L0", "wave": 0, "priority": 30, "title": "CPU audit",  "prompt_file": "prompts/E01.md", "plan_enabled": false},
    {"id": "E02", "lane": "L1", "wave": 1, "priority": 20, "title": "Screen",     "prompt_file": "prompts/E02.md", "hard_deps": ["E00"], "plan_enabled": true, "plan_after": []},
    {"id": "E03", "lane": "L1", "wave": 2, "priority": 10, "title": "Full run",   "prompt_file": "prompts/E03.md", "hard_deps": ["E02"], "wait_review_of": ["E02"], "plan_enabled": true, "plan_after": ["E00"]}
  ]
}
```

### Dependency Semantics
- **`hard_deps`**: Every upstream node must end in `PROCEED`; any `KILL`, `SKIPPED_UPSTREAM_KILL`, `ERROR`, or `STOPPED` immediately skips the node (`SKIPPED_UPSTREAM_KILL`).
- **`soft_deps`**: Wait until upstream reaches any terminal state (`PROCEED`, `KILL`, `ERROR`, `SKIPPED_UPSTREAM_KILL`) so the node can adapt (e.g., degrade from M4+M5 to M4-only).
- **`wait_review_of`**: Subset of deps whose blind review (+ any fix rounds and rechecks) must finish before the node reads the final beacon (ignored under `review_gating: "none"`). Use this on expensive gated children (e.g., `Stage-0 -> Full Scale`).
- **`plan_after`**: Early trigger for the pipelined `/deep-plan` mini-planner. While `hard_deps` run, the mini-planner prepares `<node>/mini_plan.md` ahead of time. `fast-agent validate` rejects any cycle across `hard_deps ∪ soft_deps ∪ blocking plan_after ∪ lane order`.
- **`command`**: Optional argv list on any node to execute a deterministic command (`CommandProvider`) with zero LLM cost (supports `{{NODE_DIR}}`, `{{NODE_ID}}`, `{{RUN_DIR}}`, `{{REPO_DIR}}`).

## `fast-worker` Hardware Bridge (`fast-agent hw-run`)

Use `fast-agent hw-run` to submit GPU and ANE work to `fast-worker`. The `--target` option labels the job. Select hardware with `--require`. Omitting `--est-sec` and `--timeout-sec` keeps the scheduler's profile defaults, including the short timeout on `express`.

```bash
# Local GPU node
fast-agent hw-run --target m4 --profile gpu --node-id E04 \
  --require gpu_family=Apple9 --est-sec 240 --timeout-sec 900 \
  ./run/E04/run.py -- --max-len 65536

# Remote node with workspace bundle sync + portable base64 script staging
fast-agent hw-run --target m5 --profile gpu --node-id E04 \
  --require chip=M5 --sync-bundle --est-sec 300 --timeout-sec 900 \
  ./run/E04/run.py -- --max-len 32768
```

## Agent Instructions

See [skills/fast-agent/SKILL.md](skills/fast-agent/SKILL.md) for the canonical agent skill instructing coding agents how to design, validate, launch, monitor, and override `fast-agent` DAGs.
