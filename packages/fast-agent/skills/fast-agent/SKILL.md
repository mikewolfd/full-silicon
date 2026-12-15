---
name: fast-agent
description: >-
  Design, validate, launch, monitor, and override warm-lane, beacon-gated
  multi-agent DAGs using `fast-agent` (with pipelined `/deep-plan` mini-planners,
  async blind reviewers, fixes by the executor's own warm session, optional
  `/steal` follow-ups, and `fast-worker` hardware
  bridging). Use whenever orchestrating 3+ dependent agent tasks, multi-wave
  experiment suites, or parallel coding/verification pipelines across Codex and
  Claude CLIs.
---

# `fast-agent` — Warm-Lane, Beacon-Gated Multi-Agent DAG Runner

Use `fast-agent` (`packages/fast-agent`) instead of ad-hoc shell loops or dozens of cold one-off agent invocations whenever executing a multi-node, dependency-gated workflow across Codex (`codex`), Claude (`claude`), and deterministic commands.

## Core Design Principles

1. **Group overlapping nodes into persistent warm lanes (`L0..Lk`):**
   - Add `--survey` to `fast-agent run` to map the checkout once with the read-only primary executor. Only executor tasks matching its provider and model fork the saved briefing. Resume reuses it. Leave `fork_from` unset in this mode.
   - Use the default rolling session when later work needs earlier turns. For independent siblings, set `lanes[].fork_from` to the UUID of an idle, short briefing saved with the same Codex or Claude account. Each new execution forks the parent. With warm resume enabled, pauses and self-fixes go back to that child. Reviewers stay separate. This shares conversation history only. Keep command nodes separate, coordinate shared files explicitly and measure cache hits before claiming savings.
   - Assign each lane its minimal required `skills` list; `fast-agent` preloads those `SKILL.md` files **once** on Turn 1 and resumes the session warm for subsequent nodes in the lane (falling back to cold automatically if `resume` fails).
   - Keep lane-shared helpers/caches in `<run_dir>/lanes/<lane_id>/` (strictly outside tracked repo paths when `forbid_repo_edits: true`).
2. **Pipeline `/deep-plan` mini-planners (`P_k`) ahead of expensive waves:**
   - Enable `plan_enabled: true` with an early `plan_after` trigger on Wave `N+1` nodes so a strictly read-only mini-planner ingests landed upstream receipts, verifies exact live `file:line` seams and kill lists, and writes `<node>/mini_plan.md` *while* Wave `N` is still executing.
   - Set `abort_on_plan_abort: true` when you want an early `ABORT` mini-plan to short-circuit execution into `KILL` with zero wasted executor tokens or GPU time.
3. **Decouple execution from verification (no self-certification):**
   - Use an independent `reviewer.mode = "read-only"` session. Ask reviewers to inspect the node outputs and `pre_audit.json` only. The runner separates provider transcripts from those outputs. It cannot enforce filesystem isolation.
   - Gate expensive downstream nodes with `wait_review_of: ["<upstream>"]` so a broken upstream harness is fixed or flipped to `KILL` before launching heavy follow-up work.
   - Fixes reuse the executor's warm session by default (the agent that did the work fixes it; rechecks reuse the reviewer's session). Use `"fix_with": "fixer"` when you need an independent hindsight-safe fixer that never saw the executor's reasoning. Cap `max_fix_rounds` at `1` (or `2` max).
4. **Enforce hard invariants at the host boundary:**
   - Keep `audit.fail_closed_on_hard_invariants: true`. Require a matching `node_id`, real JSON `true` for both success flags, all required artifacts and a passing host audit. A failed execution cannot be approved by a fixer.
   - Require every executor prompt to write `<node_dir>/verdict.json`:
     ```json
     {
       "node_id": "<ID>",
       "tag": "PROCEED | KILL | ERROR",
       "summary": "One concise sentence with headline numbers",
       "hard_invariants_ok": true,
       "negative_controls_passed": true,
       "metrics": {},
       "kill_reason": null,
       "forfeit_diagnosis": null
     }
     ```
5. **Respect hardware scheduling and proxy lifetimes:**
   - Route all Apple Silicon GPU, ANE, benchmark, and multi-core CPU scripts through `fast-agent hw-run` (wrapping `fast-worker run` cleanly for both local and `--sync-bundle` remote nodes).
   - Run `fast-agent doctor` first. When a loopback `HTTPS_PROXY` is detected, run `fast-agent run` in the **foreground** of a long-lived/backgrounded shell task so the proxy survives the entire DAG.

## Standard Workflow

```bash
# 1. Preflight check (providers, versions, fast-worker, loopback proxy)
.venv/bin/fast-agent doctor

# 2. Scaffold or write dag.json + prompts/
.venv/bin/fast-agent init <work_dir> --repo-dir "$PWD" --template research-dag

# 3. Validate schema, file paths, skill paths, and lane-augmented acyclicity
.venv/bin/fast-agent validate <work_dir>/dag.json

# 4. Dry-run for setup only. Inspect verify_cmd before --mock because verifiers still execute.
.venv/bin/fast-agent run <work_dir>/dag.json --dry-run
.venv/bin/fast-agent run <work_dir>/dag.json --mock

# 5. Launch full DAG (foreground inside a backgrounded shell task)
.venv/bin/fast-agent run <work_dir>/dag.json

# 6. Monitor, pause, resume, override or stop
.venv/bin/fast-agent status <work_dir>/run --fw
.venv/bin/fast-agent pause <work_dir>/run [--lane L1] [--immediate] [--detach]
.venv/bin/fast-agent resume <work_dir>/run [--lane L1]
.venv/bin/fast-agent beacon set <work_dir>/run <NODE_ID> KILL --reason "..."
.venv/bin/fast-agent stop <work_dir>/run
```

## Pause & Resume Without Losing Context

- Never freeze streaming LLM agents (`codex`/`claude`) with `SIGSTOP`—their HTTP/proxy connections will time out.
- Use **`fast-agent pause <run_dir>`** (graceful: finishes the current turn and holds the lane warm) or **`fast-agent pause <run_dir> --lane <L>`** (pauses one lane while siblings keep running).
- Use **`fast-agent pause <run_dir> --immediate`** to interrupt an active turn mid-flight: `fast-agent` captures the live `session_id`/`thread_id` from JSONL stdout, saves it to `lane_sessions.json`, tears down the child process group (`os.killpg`), and marks the node `PAUSED` (`paused_mid_turn=true`). Add **`--detach`** to exit the orchestrator cleanly across shell restarts or laptop sleep.
- Run `fast-agent resume <run_dir>` to wake or relaunch a runner. Use `--mock` for a mock run. Use a fresh run when changing the backend or task inputs. A compatible session resumes in place. A cold restart archives earlier execution outputs. An interrupted verifier retries independently.
- Agents run directly. Schedule their hardware and multi-core tasks through `fast-worker` explicitly. Keep `FAST_WORKER_OWNER` in child environments. The runner cancels unfinished jobs with that exact owner on the configured coordinator after interruptions and at run completion. Check `fast-worker status --why` for jobs launched elsewhere.
- Agent retries back off from 30 seconds up to 120 seconds. A retry must wait for process and worker cleanup. Commands have no automatic retry. `--no-steal` overrides per-node opt-ins.

## Role Skills & `/steal` Follow-Ups

- Reviewers are offered `semi-formal-code-review`, `semi-formal-architecture-review`, `etl-workflow`, and `greybeard` as selective lenses (`"lens_skills"`): each review reads only the ones that fit the node and names them. Stealers preload `steal` plus the in-repo ML skills (`apple-silicon-ml-optimizer`, `frontier-ml-architect`, `frontier-math-prover`) via `"skills"`. Override either key per role with names or paths; an empty list disables the default. Check the resolved lists with `fast-agent validate`.
- Add `--steal` to `fast-agent run` (or `resume`) for an advisory forensic pass per node after review/fix settles. It never changes beacons or blocks downstream work; read `steal_index.md` at the end. It proposes tickets unless `"steal": {"create_tickets": true}`; registry write-backs always need human approval.

## Choosing Edge Types & Failure Routing

- Use **`hard_deps`** when an upstream `KILL` invalidates the downstream work (e.g., Stage-0 screen → powered scale-up; rollback parity → rollback loop).
- Use **`soft_deps`** when the downstream node should still run in degraded/adapted mode (e.g., remote sync check → M4-only fallback).
- Use **`wait_review_of`** selectively on high-cost gate nodes; every other review is already non-blocking. For a fully async run, set `"concurrency": {"review_gating": "none"}` or pass `--async-reviews`: nothing waits on reviews, and a fix that later flips a verdict flags started dependents with `!`.
- Ctrl-C or closing the terminal checkpoints in-flight turns (detach-pause); `fast-agent resume` continues them. `fast-agent stop` ends the run as `stopped`, and a later `resume` re-runs whatever it cut off.
- Check `<run_dir>/beacons/*.beacon` and `<run_dir>/status.md` for live state (`*` = manual override, `!` = an upstream result or its artifacts changed by a fix after this node started).

## Common Pitfalls to Avoid

- **Hidden lane-order cycles:** Adding a `hard_dep`, `soft_dep`, or blocking `plan_after` that points backward across two sequential lanes creates a deadlock; always run `fast-agent validate` before launching.
- **Re-reading 150 KB of skills on every node:** Always list shared skills at the **lane** level (`lanes[].skills`) and keep `warm_resume: true`.
- **Shared checkout.** All lanes use the top-level `repo_dir`. Keep `audit.forbid_repo_edits: true` for experiments. For independent coding checkouts, use separate manifests and run directories for the prepared worktrees.
- **Unchecked bash wrappers for remote nodes:** Prefer `fast-agent hw-run --sync-bundle` over hand-rolled bash wrappers to avoid macOS bash-3.2 and BSD/GNU `base64` portability bugs.
