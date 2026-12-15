# Contributing to `Full Silicon` (`full-silicon`)

## Development setup

```bash
git clone https://github.com/mikewolfd/full-silicon
cd full-silicon
uv sync --extra dev --extra extract --extra build
```

Preview required weights and Core ML bundles before downloading (~36-38 GB full across all 8 model packages, or ~25.6 GB with `--skip-test-extras`):

```bash
.venv/bin/python scripts/setup_all.py --dry-run
make setup SETUP_ARGS="--packages bge-small,pplx"
```

## Verification and test targets

Use the [verification commands](AGENTS.md#verification-and-hygiene) from the repository root. `make test-cpu-pausable` schedules the CPU regression suite. For a native C++ or Objective-C++ rebuild, run `.venv/bin/fast-worker run --profile cpu --pausable -- make native`.

For a quick hardware check or a standard timed run, use the [worker profiles and examples](AGENTS.md#running-jobs). The [multi-machine guide](packages/fast-worker/README.md#multi-machine-lab-mode) covers coordinator setup, remote workers, and workspace bundles.

## Monorepo layout and sibling synchronization

Six packages (`fast-shared`, `fast-bge-small`, `fast-embeddinggemma-2`, `fast-gpt-oss`, `fast-gemma4`, `fast-decision-models`) mirror standalone sibling checkouts when developed locally, while `fast-pplx`, `fast-qwen3`, `fast-qwen4`, `fast-ocr`, and `fast-worker` live only in this repository.

```bash
make sync             # Copy clean sources from sibling ../fast-* checkouts
make sync-check       # Verify monorepo copies match sibling checkouts
make sync-clean-check # Also require clean git working trees in siblings
make leak-check       # Scan tracked files for local paths or private strings
```

## Agent guides and skills

Repository guidance for automated coding agents lives in [`AGENTS.md`](AGENTS.md) and [`CLAUDE.md`](CLAUDE.md). Canonical skills (`apple-silicon-ml-optimizer`, `frontier-ml-architect`, and `frontier-math-prover`) live in [`packages/fast-shared/skills/`](packages/fast-shared/skills) and are exposed via relative symlinks in `.agents/skills/` as well as `claude --plugin-dir ./packages/fast-shared`. Keep skill edits inside `packages/fast-shared/skills/` rather than duplicating skill trees outside the repository.

## Benchmarks

For cross-silicon methodology, dataset definitions, and reproducible CLI invocations, see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#8-reproducible-cli-invocations). Hardware dispatch policies live in [runtime_lessons.py](packages/fast-shared/src/fast_shared/runtime_lessons.py).
