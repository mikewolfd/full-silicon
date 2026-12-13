"""The outer job must still own the lock while nested workers are reaped."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.bench_lib.supervised import run_extra_process


def _run(code, cwd, timeout):
    return run_extra_process(
        [sys.executable, "-c", code], cwd=str(cwd), env=os.environ.copy(),
        capture_output=True, text=True, timeout=timeout,
    )


def test_extra_process_result(tmp_path):
    p = _run("print('done'); raise SystemExit(3)", tmp_path, 5)
    assert p.stdout == "done\n" and not p.stderr and p.returncode == 3


@pytest.mark.parametrize("detached", [True, False])
def test_extra_timeout_reaps_nested_worker(tmp_path: Path, detached: bool):
    code = f"""
from pathlib import Path
import subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"],
                         start_new_session={detached})
Path("nested.pid").write_text(str(child.pid))
child.wait()
"""
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            _run(code, tmp_path, 1.5)
        # This is deliberately synchronous. A delayed cleanup after return is a failure.
        pid = int((tmp_path / "nested.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()


@pytest.mark.parametrize("runner", ["extra", "json", "public"])
@pytest.mark.parametrize("inherit", [False, True])
def test_already_exited_coordinator_reaps_detached_session(tmp_path, runner, inherit):
    """No wait between Popen and _exit. Pipes cannot be the ownership signal."""
    from fast_shared.bench import run_isolated_json_worker
    from scripts.public_baselines import run_subprocess_with_killpg

    code = f"""
import os, subprocess, sys
from pathlib import Path
streams = {{}} if {inherit} else dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"],
                      start_new_session=True, **streams)
Path("nested.pid").write_text(str(p.pid))
os._exit(0)
"""
    cmd = [sys.executable, "-c", code]
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True)
    try:
        if runner == "json":
            result = run_isolated_json_worker(cmd, cwd=tmp_path, timeout_sec=1.5)
            assert result["timed_out"] is inherit
        else:
            def run():
                if runner == "extra":
                    return _run(code, tmp_path, 1.5)
                return run_subprocess_with_killpg(cmd, cwd=tmp_path, timeout_sec=1.5)
            if inherit:
                with pytest.raises(subprocess.TimeoutExpired):
                    run()
            else:
                assert run().returncode == 0
        pid = int((tmp_path / "nested.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()


@pytest.mark.parametrize("runner", ["extra", "json", "public"])
def test_cancellation_reaps_before_supervisor_returns(tmp_path, runner):
    import signal
    import time

    root = Path(__file__).resolve().parents[1]
    coordinator = """
import os, subprocess, sys
from pathlib import Path
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True)
Path("nested.pid").write_text(f"{os.getpid()} {p.pid}")
p.wait()
"""
    command = f"""
from fast_shared.bench import run_isolated_json_worker
from scripts.bench_lib.supervised import run_extra_process
from scripts.public_baselines import run_subprocess_with_killpg
import sys, os
cmd = [sys.executable, "-c", {coordinator!r}]
if {runner!r} == "extra":
    run_extra_process(cmd, cwd=os.getcwd(), env=os.environ, capture_output=True, text=True, timeout=8)
elif {runner!r} == "json":
    run_isolated_json_worker(cmd, timeout_sec=8)
else:
    run_subprocess_with_killpg(cmd, timeout_sec=8)
"""
    path = tmp_path / "nested.pid"
    # A worker bundle can share an interpreter with a different editable checkout.
    sources = [root, root / "packages/fast-shared/src", root / "packages/fast-worker/src"]
    proc = subprocess.Popen(
        [sys.executable, "-c", command], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, sources))}, start_new_session=True,
    )
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        deadline = time.monotonic() + 5
        while not (path.exists() and path.stat().st_size) and time.monotonic() < deadline:
            time.sleep(0.02)
        pids = [int(pid) for pid in path.read_text().split()]
        assert len(pids) == 2
        proc.terminate()
        assert proc.wait(timeout=5) == 128 + signal.SIGTERM
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_supervision_preserves_stdin_stdout_and_restores_handlers(tmp_path):
    import signal
    from scripts.public_baselines import run_subprocess_with_killpg

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    p = run_subprocess_with_killpg(
        [sys.executable, "-c", "import time, sys; time.sleep(.3); print(sys.stdin.read())"],
        cwd=tmp_path, timeout_sec=4, input_text="case",
    )
    assert p.stdout == "case\n" and not p.stderr
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers


def test_redirected_worker_survives_both_leaders_until_cleanup(tmp_path):
    """The surviving worker's PID differs from its detached process group ID."""
    session = """
import os, subprocess, sys
from pathlib import Path
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"],
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL)
Path("member.pid").write_text(f"{worker.pid} {os.getpgid(worker.pid)} {os.getpid()}")
os._exit(0)
"""
    coordinator = f"""
import os, subprocess, sys
p = subprocess.Popen([sys.executable, "-c", {session!r}], start_new_session=True)
assert p.wait() == 0
os._exit(0)
"""
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"], start_new_session=True)
    try:
        assert _run(coordinator, tmp_path, 5).returncode == 0
        member, group, leader = map(int, (tmp_path / "member.pid").read_text().split())
        assert member != group == leader
        with pytest.raises(ProcessLookupError):
            os.kill(member, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()


def test_new_orphan_still_owns_a_second_detached_session(tmp_path):
    """Only the intermediate child is visible among the newly adopted orphans."""
    nested = """
import os, subprocess, sys, time
from pathlib import Path
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"],
                     start_new_session=True)
Path("nested.pid").write_text(f"{os.getpid()} {p.pid}")
time.sleep(15)
"""
    coordinator = f"""
import os, subprocess, sys, time
from pathlib import Path
p = subprocess.Popen([sys.executable, "-c", {nested!r}], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
while not Path("nested.pid").exists():
    time.sleep(0.002)
os._exit(0)
"""
    assert _run(coordinator, tmp_path, 5).returncode == 0
    pids = list(map(int, (tmp_path / "nested.pid").read_text().split()))
    assert len(pids) == 2
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_timeout_keeps_buffered_diagnostic_after_reap(tmp_path, monkeypatch):
    """A deadline can expire while the final stderr bytes are still in the pipe."""
    import select
    from fast_shared.bench import run_isolated_json_worker

    communicate = subprocess.Popen.communicate

    def at_deadline(proc, *args, **kwargs):
        if proc.returncode is None and proc.args[1:2] == ["-c"]:
            assert select.select([proc.stderr], [], [], 4)[0]
            raise subprocess.TimeoutExpired(proc.args, kwargs["timeout"])
        return communicate(proc, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", at_deadline)
    result = run_isolated_json_worker(
        [sys.executable, "-c", "import os,time; os.write(2,b'last diagnostic'); time.sleep(8)"],
        cwd=tmp_path, timeout_sec=0,
    )
    assert result["timed_out"]
    assert result["stderr_tail"] == ["last diagnostic"]


@pytest.mark.parametrize("exit_code", [0, 7])
def test_final_poll_timeout_preserves_exited_child_code_and_streams(tmp_path, monkeypatch, exit_code):
    """A child exiting during a 250 ms communicate poll must not be mislabeled as timeout."""
    from fast_shared.bench import run_isolated_json_worker, run_supervised_process

    orig_communicate = subprocess.Popen.communicate
    marker = f"__FS_Z5MP_FINAL_POLL_{exit_code}__"

    def make_injector():
        fired = False

        def injected(proc, *args, **kwargs):
            nonlocal fired
            is_target = any(marker in str(arg) for arg in (proc.args or ()))
            if is_target and not fired:
                fired = True
                # Let the child finish writing both pipes and exit before raising
                # the simulated 250 ms poll TimeoutExpired.
                proc.wait(timeout=5)
                raise subprocess.TimeoutExpired(proc.args, kwargs.get("timeout", 0.25))
            return orig_communicate(proc, *args, **kwargs)

        return injected

    # 1. Direct run_supervised_process preserves exit code, stdout, and stderr.
    monkeypatch.setattr(subprocess.Popen, "communicate", make_injector())
    code = (
        f"import sys; _m = {marker!r}; "
        f"sys.stdout.write('final-stdout\\n'); sys.stderr.write('final-stderr\\n'); "
        f"sys.stdout.flush(); sys.stderr.flush(); raise SystemExit({exit_code})"
    )
    completed = run_supervised_process([sys.executable, "-c", code], cwd=tmp_path, timeout=30.0)
    assert completed.returncode == exit_code
    assert completed.stdout == "final-stdout\n"
    assert completed.stderr == "final-stderr\n"

    # 2. run_isolated_json_worker preserves ok/failed status without double-reporting timeout.
    monkeypatch.setattr(subprocess.Popen, "communicate", make_injector())
    json_code = (
        f"import json, sys; _m = {marker!r}; "
        "out_file = sys.argv[sys.argv.index('--worker-out-file') + 1]; "
        f"open(out_file, 'w').write(json.dumps({{'exit_code': {exit_code}}})) if {exit_code} == 0 else None; "
        "sys.stdout.write('worker-stdout\\n'); sys.stderr.write('worker-stderr\\n'); "
        f"sys.stdout.flush(); sys.stderr.flush(); raise SystemExit({exit_code})"
    )
    res = run_isolated_json_worker([sys.executable, "-c", json_code], cwd=tmp_path, timeout_sec=30.0)
    assert res["timed_out"] is False
    assert res["returncode"] == exit_code
    assert res["stdout"] == "worker-stdout\n"
    assert res["stderr"] == "worker-stderr\n"
    assert res["stderr_tail"] == ["worker-stderr"]
    if exit_code == 0:
        assert res["status"] == "ok"
        assert res["payload"] == {"exit_code": 0}
    else:
        assert res["status"] == "failed"
        assert res["payload"] is None


@pytest.mark.parametrize("detached", [False, True])
def test_inherited_open_pipe_after_exit_remains_bounded_and_reaps_group(tmp_path, detached):
    """An exited leader whose grandchild holds pipes open must still time out quickly and reap."""
    import time
    from fast_shared.bench import run_supervised_process

    code = f"""
import os, subprocess, sys
from pathlib import Path
os.write(2, b"before-exit-diag\\n")
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"],
                      start_new_session={detached})
Path("held.pid").write_text(str(p.pid))
os._exit(0)
"""
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], start_new_session=True)
    try:
        t0 = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired) as exc_info:
            run_supervised_process([sys.executable, "-c", code], cwd=tmp_path, timeout=30.0)
        elapsed = time.monotonic() - t0
        assert exc_info.value.timeout == 30.0
        assert getattr(exc_info.value, "returncode", None) == 0
        assert "before-exit-diag" in (exc_info.value.stderr or "")
        # Must remain bounded near the two 250 ms polls, nowhere near the 30 s deadline.
        assert elapsed < 5.0, f"inherited open pipe took {elapsed:.2f}s (expected < 5s)"
        pid = int((tmp_path / "held.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()


def test_real_deadline_remains_bounded_and_reaps_child(tmp_path):
    """A genuinely hanging child hits the configured deadline and is synchronously reaped."""
    import time
    from fast_shared.bench import run_supervised_process

    code = """
import os, time
from pathlib import Path
Path("hang.pid").write_text(str(os.getpid()))
time.sleep(20)
"""
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as exc_info:
        run_supervised_process([sys.executable, "-c", code], cwd=tmp_path, timeout=0.4)
    elapsed = time.monotonic() - t0
    assert exc_info.value.timeout == 0.4
    assert 0.3 <= elapsed < 4.0
    pid = int((tmp_path / "hang.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("persistent_ambiguity", [False, True])
def test_teardown_recheck_handles_transient_lag_and_refuses_ambiguity(
    tmp_path, monkeypatch, persistent_ambiguity
):
    """Scoped negative fixture: brief disappearance succeeds; persistent group refuses ambiguity."""
    import fast_worker.executor as fw_exec
    import fast_worker.placement as fw_place
    from fast_shared.bench import run_supervised_process

    real_force_kill = fw_exec._force_kill_and_reap_pgid
    real_list_pgid = fw_place.list_pgid_pids
    state: dict[str, object] = {"target_pgid": None, "killed": False, "recheck_calls": 0}

    def wrapped_force_kill(proc, pgid, *args, **kwargs):
        state["target_pgid"] = pgid
        try:
            return real_force_kill(proc, pgid, *args, **kwargs)
        finally:
            state["killed"] = True

    def scoped_list_pgid(pgid: int) -> list[int]:
        # Strictly scoped to the single target PGID after real teardown ran, preventing
        # double reporting or interference with unrelated process groups.
        if state["killed"] and pgid == state["target_pgid"]:
            state["recheck_calls"] = int(state["recheck_calls"]) + 1
            if persistent_ambiguity or int(state["recheck_calls"]) <= 2:
                return [999999]
        return real_list_pgid(pgid)

    monkeypatch.setattr(fw_exec, "_force_kill_and_reap_pgid", wrapped_force_kill)
    monkeypatch.setattr(fw_place, "list_pgid_pids", scoped_list_pgid)

    code = """
import os, time
from pathlib import Path
Path("target.pid").write_text(str(os.getpid()))
time.sleep(20)
"""
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], start_new_session=True)
    try:
        if persistent_ambiguity:
            with pytest.raises(RuntimeError, match="benchmark worker teardown could not be verified"):
                run_supervised_process([sys.executable, "-c", code], cwd=tmp_path, timeout=0.35)
        else:
            with pytest.raises(subprocess.TimeoutExpired) as exc_info:
                run_supervised_process([sys.executable, "-c", code], cwd=tmp_path, timeout=0.35)
            assert exc_info.value.timeout == 0.35
            assert int(state["recheck_calls"]) >= 2

        pid = int((tmp_path / "target.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()
