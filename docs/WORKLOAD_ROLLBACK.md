# Rolling back the gateway

**Keep the previous build at `ac1d134f` away from the batch directory and from conversation continuations.** It accepts failed, cancelled and unverified turns. It cannot interpret the new pending Responses snapshots, and it can repeat local work interrupted before the result was saved.

1. Stop admissions and automated client retries. Refuse affected requests with HTTP 503 at the upstream router before any response body or streaming event. If individual routes cannot be blocked, leave the old listener offline.
2. Stop the gateway writer. Keep the original private batch directory intact, including `.batch-journal`, uploaded files, worker inputs, launch markers and output files. Retain the original coordinator job records. A worker can still be running after the gateway exits. Inspect `fast-worker status --why --all` without cancelling or requeueing jobs.
3. If limited rollback is necessary, run the previous build in isolation with fresh storage. Keep `/v1/responses`, `/v1/batches`, `/v1/messages/batches`, file routes and any generation requests requiring changed controls blocked. Only reopen independently verified routes. Never give the older process a copy of a production journal to run. It can still reach the original coordinator and absolute artifact paths.
4. Restore a compatible gateway as the sole writer with the original directory, configuration, coordinator, model bytes and packing policy. A matching request digest does not verify the last two. If either is uncertain, keep pending work offline for reconciliation (`fs-yd9t`). Poll the original batch and job IDs. Never submit replacements for unresolved work.

A local call now records its row numbers before it can run. If the gateway exits before committing the result, recovery reports the affected rows as errors. A start record can survive even when the engine never ran. Rows with committed results stay readable and untouched rows can proceed. Older local and automatic batches lack proof of which pending rows started, so recovery refuses uncertain calls. A worker submission with a lost acknowledgement stays pending until the original job can be identified. Missing history returns 404. Failed, cancelled, unknown and statusless history returns 400. Completed and incomplete turns can continue.

## Reproduce the rehearsal

The [CPU rehearsal](../packages/fast-shared/tests/rehearse_gateway_rollback.py) creates synthetic SQLite databases, closes each writer, and restarts each gateway on separate copies in fresh Python processes. It uses a recording engine and a simulated coordinator. It checks all four combinations of old and current writer and reader. It deliberately reproduces the unsafe old behavior. A passing test means the rollback restrictions above are necessary.

From a checkout containing the previous commit, use the following commands. The zip file is temporary test input.

```bash
git archive --format=zip -o tests/rollback_ac1d134f.zip ac1d134f14b69e66de37f524c153f247ede40d7e packages/fast-shared/src/fast_shared
.venv/bin/fast-worker run --profile cpu --pausable --cpu-cores 1 -- \
  .venv/bin/python -m pytest -q -s packages/fast-shared/tests/rehearse_gateway_rollback.py
rm tests/rollback_ac1d134f.zip
```

The [local interruption tests](../packages/fast-shared/tests/test_batch_recovery_cpu.py) also fail a SQLite transaction between successful groups for both batch protocols at widths 1, 2, 4, 8 and 16. These are CPU checks with synthetic records. They do not measure hardware performance or establish model identity.
