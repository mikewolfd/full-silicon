"""Explicit release rehearsal. See docs/WORKLOAD_ROLLBACK.md for the pinned archive."""
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile


BASELINE = "ac1d134f14b69e66de37f524c153f247ede40d7e"
ARCHIVE = Path(__file__).resolve().parents[3] / "tests" / "rollback_ac1d134f.zip"
STATUSES = ("completed", "incomplete", "failed", "cancelled", "unknown", "statusless")
CHAT = {"model": "test", "messages": [{"role": "user", "content": "control"}]}


class Engine:
    def __init__(self):
        self.calls = 0

    def generate_batch(self, prompts, **kwargs):
        self.calls += 1
        return SimpleNamespace(items=[
            SimpleNamespace(text="ok", finish_reason="stop", prompt_tokens=2, completion_tokens=1)
            for _ in prompts
        ], stats={})


def upload(manager, bodies, endpoint="/v1/chat/completions"):
    rows = [json.dumps(dict(custom_id=str(i), body=body)) for i, body in enumerate(bodies)]
    source = manager.file_store.create_file("\n".join(rows).encode(), filename="input.jsonl", purpose="batch")
    return manager.create_openai_batch({"input_file_id": source.file_id, "endpoint": endpoint}).batch_id


def exercise(root, seed):
    from fast_shared.batch_api import BatchManager
    from fast_shared.batch_journal import JournalError, RowResult
    from fast_shared.batch_worker import RecoveryPending
    from fast_shared.responses_api import ResponseStore, ResponsesAPIError, dispatch_responses_request
    from fast_shared.worker_bridge import BatchChunkTarget, FastWorkerBatchExecutor

    # Drive the real manager synchronously. No worker, network or model is needed.
    client = Mock(base_url="http://localhost")
    client.list_jobs.return_value = []
    client.get_job.side_effect = ConnectionError("worker status unavailable")
    executor = FastWorkerBatchExecutor(mode="fast-worker", client_override=client)
    executor._pin_local_node = lambda *_: True
    output = {}
    with patch.object(BatchManager, "_ensure_worker_started_locked"), \
            patch("fast_shared.batch_api.clear_mlx_arena"), patch("fast_shared.server.clear_mlx_arena"):
        for name in ("history", "pending", "interrupted", "worker", "attached"):
            engine, store = Engine(), ResponseStore()
            options = {}
            if name in ("worker", "attached"):
                client.reset_mock()
                def submit(spec):
                    if name == "worker":
                        raise ConnectionError("lost acknowledgement")
                    job = SimpleNamespace(job_id="job-001122334455", spec=spec, node_id=None, fencing_token=0)
                    return SimpleNamespace(job=job, deduped=False)

                client.submit_job_result.side_effect = submit
                options = dict(fast_worker_executor=executor, model_batch_targets={
                    "test": BatchChunkTarget("unused:factory", {}, profile="cpu")
                })
            with closing(BatchManager(storage_dir=root / name, chat_engines={"test": engine},
                                      default_chat_model="test", response_store=store, **options)) as mgr:
                journal = mgr.journal
                if seed:
                    if name == "history":
                        bid = upload(mgr, [{"input": s} for s in STATUSES], "/v1/responses")
                        for i, status in enumerate(STATUSES):
                            body = {"id": status}
                            if status != "statusless":
                                body["status"] = status
                            turn = dict(response=body, model="test", conversation_root_id=status,
                                        conversation_messages=CHAT["messages"], at=time.time())
                            journal.commit_rows(bid, [RowResult(i, {"response": {"status_code": 200}}, turn)])
                        journal.finish(bid, "completed", output=b"saved\n")
                        continue
                    if name == "pending":
                        store.put("prior", response={"status": "failed"}, model="test",
                                  conversation_messages=CHAT["messages"])
                        upload(mgr, [{"input": "next", "previous_response_id": "prior"}], "/v1/responses")
                        continue
                    bid = upload(mgr, [CHAT])
                    if name == "interrupted":
                        def fault(point):
                            if point == "rows.before_commit":
                                raise sqlite3.OperationalError("simulated interruption")

                        journal._checkpoint = fault
                else:
                    bid = journal.list_batches()[0].batch_id
                    if name == "history":
                        codes = []
                        for status in (*STATUSES, "missing"):
                            try:
                                req = {"input": "next", "previous_response_id": status}
                                codes.append(dispatch_responses_request(engine, req, model_name="test", store=store)[0])
                            except ResponsesAPIError as exc:
                                codes.append(exc.status)
                        output[name] = [codes, engine.calls]
                        continue
                try:
                    mgr._execute_batch("openai", bid)
                except sqlite3.OperationalError as exc:
                    assert seed and name == "interrupted" and str(exc) == "simulated interruption"
                except TypeError as exc:
                    assert name == "pending" and "unexpected keyword argument 'status'" in str(exc)
                    output[name] = ["incompatible", engine.calls]
                    continue
                except JournalError as exc:
                    assert name == "interrupted" and "Cannot repeat submitted work" in str(exc)
                    output[name] = ["incompatible", engine.calls]
                    continue
                except RecoveryPending:
                    assert name in ("worker", "attached")
                if name in ("worker", "attached"):
                    assert not journal.rows(bid)[0].result
                    output[name] = [journal.dispatches(bid, active_only=True)[0][1]["phase"],
                                    client.submit_job_result.call_count, engine.calls]
                else:
                    row = journal.rows(bid)[0].result
                    output[name] = [row["response"]["status_code"] if row else None, engine.calls]
    return output


def test_gateway_rollback(tmp_path):
    with ZipFile(ARCHIVE) as archive:
        assert archive.comment.decode() == BASELINE

    def run(path, version, action):
        src = (ARCHIVE if version == "old" else ARCHIVE.parents[1]) / "packages/fast-shared/src"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(src), os.getenv("PYTHONPATH", "")])}
        result = subprocess.check_output([sys.executable, "-B", __file__, path, version, action],
                                         env=env, text=True, timeout=30)
        return json.loads(result)

    results = {}
    for writer in ("old", "current"):
        source = tmp_path / writer
        initial = run(source, writer, "seed")
        assert initial["worker"] == ["submitting", 1, 0]
        assert initial["attached"] == ["attached", 1, 0]
        assert initial["interrupted"] == [None, 1]
        for reader in ("old", "current"):
            copy = shutil.copytree(source, tmp_path / f"{writer}-{reader}")
            results[writer, reader] = report = run(copy, reader, "resume")
            print(writer, "->", reader, json.dumps(report))
            assert report["worker"] == ["submitting", 0, 0]
            assert report["attached"] == ["attached", 0, 0]
    assert results["old", "old"]["interrupted"] == [200, 1]  # The old gateway repeats the call.
    assert results["old", "old"]["pending"] == [200, 1]
    assert results["current", "old"]["history"] == [[200] * 6 + [404], 6]
    assert results["current", "old"]["pending"] == ["incompatible", 0]
    assert results["current", "old"]["interrupted"] == ["incompatible", 0]
    for writer in ("old", "current"):
        report = results[writer, "current"]
        assert report["history"] == [[200, 200, 400, 400, 400, 400, 404], 2]
        assert report["pending"] == [400, 0]
        assert report["interrupted"] == [500, 0]


if __name__ == "__main__":
    import fast_shared

    directory, version, action = sys.argv[1:]
    assert (str(ARCHIVE) in fast_shared.__file__) == (version == "old")
    print(json.dumps(exercise(Path(directory), action == "seed")))
