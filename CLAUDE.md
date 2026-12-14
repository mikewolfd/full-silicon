# Claude Code in Full Silicon

@AGENTS.md

Keep parallel changes in worktrees under `../.fs-wt/`. Before committing or pushing, run the queued CPU suite, guard, and leak check from the [verification guide](AGENTS.md#verification-and-hygiene). Use its GPU command when the change touches hardware execution.

Load the [repo-bundled skills](AGENTS.md#in-repo-agent-skills) for hardware optimization, ML architecture, and formal proofs. Claude Code can load the bundle with `claude --plugin-dir ./packages/fast-shared`. Check the corresponding dead-ends registry before a kernel sweep or architecture experiment.

For every ML design or validation, follow [profiling and validation](AGENTS.md#profiling-and-validation). Cover B=1, intermediate batches and B>8. Apply capability limits before comparing speed and memory independently across all five budgets.
