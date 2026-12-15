# AGENTS.md — `Full Silicon` (`full-silicon`) Engineering & Agent Guide

Operating rules, verification targets, hardware scheduling workflow, and in-repo skills for AI coding agents and contributors working in `Full Silicon` (`full-silicon`).

## Workspace Layout

`Full Silicon` (`full-silicon`) is a `uv` Python 3.12+ monorepo (`packages/*`) for full-chip Apple Silicon (`M4` Apple9 & `M5+` Apple10/NAX) ML inference, training, OCR, retrieval, and hardware-aware job orchestration (full architecture, kernel, codec, setting, and env-var catalog in [`docs/INVENTORY.md`](docs/INVENTORY.md)):

| Package | Role | Platform Scope |
| --- | --- | --- |
| `packages/fast-search` | Standalone compressed vector, IVF, MaxSim, BM25, PoTAS, and hybrid search (`.vpack v3`, `OSQ`, `PQ4D`, `E8`, `L5`, C++17 SIMD, WebGPU demo, planned `crates/` Rust/WASM core) | macOS Apple Silicon + Linux `x86_64`/`ARM64` (**numpy-only core; optional Metal/MLX**) |
| `packages/fast-shared` | Shared MLX/Metal 4/Core ML/ANE runtime, `hw_check`, `agx_telemetry`, `idle_evict`, `bench`, backward-compat `fast_search` shims, and repo skills | macOS Apple Silicon (LLM CPU codecs & shims also Linux `x86_64`/`ARM64`) |
| `packages/fast-worker` | Hardware-aware job scheduler with CPU, GPU, ANE, and memory-heavy queues | macOS Apple Silicon + Linux `x86_64`/`ARM64` (**zero MLX/numpy/third-party deps**) |
| `packages/fast-agent` | Warm-lane, beacon-gated multi-agent DAG runner with pipelined `/deep-plan` mini-planners, async blind reviewers, and hindsight-safe fixers | macOS Apple Silicon + Linux `x86_64`/`ARM64` (**zero MLX/numpy/third-party deps**) |
| `packages/fast-bge-small`, `fast-embeddinggemma-2`, `fast-pplx` | Dense & contextual embedding engines (GPU + 16-core ANE `hetero`/`hetero2`) | macOS Apple Silicon |
| `packages/fast-gemma4`, `fast-qwen3`, `fast-qwen4`, `fast-gpt-oss` | Batched LLM/VLM/MoE inference, grammar-constrained JSON, rolling decode, QLoRA/GRPO | macOS Apple Silicon |
| `packages/fast-decision-models`, `fast-ocr` | `GenRM`/Laya/Kev/Skywork decision stack & 3-tier PDF/Vision/VLM OCR | macOS Apple Silicon |

## Running jobs

Use `fast-worker` for GPU, ANE, benchmark, and multi-core CPU work. Run these examples from the repository root after `uv sync --extra dev`. The first local `run` or `submit` starts the daemon. `status --why` is read-only.

| Workload | Worker options |
| --- | --- |
| Untimed CPU tests and builds | `--profile cpu --pausable` |
| RAM-heavy CPU builds, Lean proofs, or large ETL jobs | `--profile mem-heavy` |
| Core ML workloads targeting the ANE | `--profile ane` |
| Short GPU probes and hardware checks (60-second cap) | `--profile express` |
| Longer hardware suites, training, and untimed GPU sweeps | `--profile gpu` |
| Timed benchmarks, including DRAM-bound CPU search | `--profile bench --cpu-cores N` (headroom) |

```bash
.venv/bin/fast-worker run --profile express -- make hw-check
.venv/bin/fast-worker run --profile bench --est-sec 120 -- make bench-medium-2m
.venv/bin/fast-worker status --why
```

- **Job environment.** Pass variables with repeatable `-e KEY=VALUE` before `--`, or use `/usr/bin/env KEY=VALUE` after it. A shell prefix sets the CLI client's environment.
- **Machine selection.** Use `--require chip='M4 Pro'`, `--require gpu_family=Apple9` (Apple10 for M5), or `--require has_nax=true` when any matching machine can run the job. Use `--prefer node_id=...` for a preference. Reserve `--require node_id=...` for same-machine ABBA comparisons or machine-local paths with `--sync none`. For remote jobs, use `--token-file` and follow the [multi-machine setup and bundle example](packages/fast-worker/README.md#multi-machine-lab-mode).
- **Blocked jobs.** Inspect `status --why` first. For a scheduler bug, false block, lock handoff, telemetry mismatch, sync failure, or recurring friction, check `tk ls --status=open -T fast-worker`. Add a note to the matching ticket or create one tagged `fast-worker`. Include the exact reason, user impact, and relevant `file:line`, with personal paths and hostnames removed. Give new tickets pure-CPU acceptance criteria. See the [worker guide](packages/fast-worker/README.md#profiles--dynamic-knobs) for live tuning, server eviction, and legacy lock behavior.

### Profiling and validation

Apply the [profiling guide](packages/fast-shared/skills/apple-silicon-ml-optimizer/references/profiling.md) to every ML proposal, review and validation.

- Always consider **B=1** and multiple batch sizes including **B>8**. B means examples processed together. Test 1, 2, 4, 8 and 16 plus relevant production sizes where safe. Report requested, admitted and observed active B. Explain any gaps or clamps.
- Gate on accuracy independently for each capability. Review critical errors case by case. Judge speed and memory separately for each workload and batch. Choose the fastest qualified option that fits, and the smallest qualified option meeting the throughput and latency requirements.
- **Treat "hard" floors and ceilings as signals, not absolutes.** Always go with what is best holistically across real end-to-end quality, latency/throughput, memory fit, and complexity (do not let an arbitrary metric cutoff reject a strict Pareto improvement or select a worse overall option). Keep every raw receipt, missed target, and caveat visible, and keep genuine physical, safety, and correctness boundaries intact (real OOM/swap pressure, memory safety, parity/data integrity, and zero-leak guards).
- Check the measured full-job peak against **8, 16, 24, 36 and 48 GB** decimal buckets under the chosen 78–80% policy. Reuse the measurement for every fitting bucket. Keep hardware support and live headroom separate. Withhold a winner when evidence is incomplete.

### Standard benchmarks

Use short Stage-0 probes to decide whether a candidate warrants a longer run. Use `--quiesce strict` to investigate unusual results on a quiet machine.

Before shipping an optimization, claiming a speedup, or publishing a cross-machine comparison, run the appropriate standard harness under `--profile bench`. This includes timed CPU retrieval because it shares DRAM bandwidth with other workloads.

| Question | Harness |
| --- | --- |
| Does the change improve task accuracy or effective outcome throughput within the memory ceiling? | [benchmark_outcomes.py](scripts/benchmark_outcomes.py), `run` and `compare` for paired ABBA runs |
| Does the gain hold on end-to-end text, long-context, or OCR workloads? | [benchmark_hardest.py](scripts/benchmark_hardest.py), including the `bench-*` Make targets, stock MLX baselines, and showcase profiles |
| How do throughput, peak Metal memory, or UMA footprint change across packages? | [benchmark_monorepo.py](scripts/benchmark_monorepo.py), or the package-owned benchmark for a single subsystem |

## Verification and hygiene

Run the checks relevant to your change before merging or pushing. `make test-cpu-pausable` submits its own worker job. If macOS path validation rejects the `/tmp` symlink, pass `-e TMPDIR=/private/tmp` on an explicit worker submission.

```bash
make test-cpu-pausable
.venv/bin/fast-worker run --profile gpu --est-sec 1800 -- make test-hw
.venv/bin/fast-worker run --profile cpu --pausable -- make guard
.venv/bin/fast-worker run --profile cpu --pausable --cpu-cores 8 -- make spill-guard
make leak-check
make worker-status
make sync-check
```

### Repository invariants

1. **Zero leaks in tracked files:** Never commit absolute macOS home paths, tilde home-directory shortcuts in docs/code/tests (use `$HOME/...` in docs and `Path.home()` in Python), private hostnames/IPs, or personal identifiers. Always verify with `make leak-check` (or `scripts/leak_check.py`).
2. **`fast-worker` stays pure Python stdlib:** Never add `mlx`, `numpy`, `fast_shared`, or third-party runtime imports to `packages/fast-worker/src/`. Keep bare `import fast_worker` `< 10 ms` and Linux x86_64 CI MLX-free.
3. **Apple Silicon UMA & subprocess isolation:** Never `fork()` after Metal/ObjC/Core ML init (`spawn` or `subprocess.Popen` only). Enforce `<= 78–80%` wired UMA budgets (`swap_delta_mib <= 0` for Row-61 receipts). Run heavy GPU jobs in killable child process groups (`start_new_session=True` + `os.killpg` teardown before releasing locks) so XNU reclaims `IOAccelerator` Metal heaps.
4. **Never assume every Mac has E-cores:** M5 Pro and M5 Max have `has_eff_cores = False` (`perflevel1 == 0`); gate E-core `taskpolicy -c background` dynamically on `eff_cores > 0`, falling back to `-c utility`.

## In-Repo Agent Skills

This repository ships three canonical skills under `packages/fast-shared/skills/` (exposed at workspace root via `.agents/skills/` and bundled by `packages/fast-shared/.claude-plugin/plugin.json` and `.codex-plugin/plugin.json`):

- **[`apple-silicon-ml-optimizer`](packages/fast-shared/skills/apple-silicon-ml-optimizer/SKILL.md):** Apple Silicon M4/M5 rooflines, Metal 4 MPP, MLX/ANE/Core AI/CPU-SME optimization, OCR/VLM playbooks, `fast-worker` scheduling, and the empirical `dead-ends-registry.md` (check before writing kernels or running sweeps).
- **[`frontier-ml-architect`](packages/fast-shared/skills/frontier-ml-architect/SKILL.md):** First-principles ML architecture analysis, sequence mixers, quantization geometry, RLVR/test-time scaling, and `assumption-inversions-and-dead-ends.md`.
- **[`frontier-math-prover`](packages/fast-shared/skills/frontier-math-prover/SKILL.md):** Formal Lean 4 proving, `sorry` completion, `scripts/audit_lean_proof.py` soundness/vacuity audits, computer-assisted zero-float certificates, and informal pessimistic verification loops.
