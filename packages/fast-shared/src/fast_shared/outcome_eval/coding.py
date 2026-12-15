"""Deterministic zero-dependency ``killpg``-sandboxed Python coding benchmark (``MBPP`` / ``HumanEval+``).

Pure Python standard library only (zero ``mlx``, ``datasets``, ``torch``, or ``scipy`` imports).
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

CODING_ERROR_KINDS: tuple[str, ...] = (
    "ok",
    "syntax",
    "import",
    "runtime",
    "assertion",
    "timeout",
    "memory",
    "unknown",
)
DEFAULT_SANDBOX_TIMEOUT_SEC: float = 5.0
DEFAULT_SANDBOX_MAX_MEMORY_BYTES: int = 512 * (1 << 20)
DEFAULT_SANDBOX_MAX_OUTPUT_BYTES: int = 65536

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>.*\Z", re.IGNORECASE | re.DOTALL)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_FENCED_PY_RE = re.compile(r"```(?:python|py)[ \t]*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)
_FENCED_ANY_RE = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\r?\n(.*?)```", re.DOTALL)
_FENCED_UNCLOSED_RE = re.compile(r"```(?:python|py|[A-Za-z0-9_+-]*)[ \t]*\r?\n(.*)\Z", re.IGNORECASE | re.DOTALL)
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")

# Executed in an isolated ``python -I`` child inside a fresh session (``start_new_session=True``).
# Applies ``RLIMIT_CPU`` / ``RLIMIT_AS`` / ``RLIMIT_FSIZE`` inside the spawned child rather than
# ``preexec_fn`` so the parent uses ``posix_spawn`` and never calls ``fork()`` after Metal/ObjC init.
_SANDBOX_RUNNER_SOURCE = r'''
import json as _json
import os as _os
import resource as _resource
import socket as _socket_mod
import sys as _sys
import traceback as _traceback

def _run() -> None:
    cfg_path = _sys.argv[1]
    with open(cfg_path, "r", encoding="utf-8") as _cf:
        cfg = _json.load(_cf)
    _sys.argv = ["<candidate>"]

    nonce = str(cfg["nonce"])
    status_path = str(cfg["status_path"])
    setup_path = str(cfg["setup_path"])
    code_path = str(cfg["code_path"])
    tests_path = str(cfg["tests_path"])
    cpu_sec = int(cfg["cpu_sec"])
    mem_bytes = cfg["mem_bytes"]
    fsize_bytes = int(cfg["fsize_bytes"])

    with open(setup_path, "r", encoding="utf-8") as _sf:
        setup_src = _sf.read()
    with open(code_path, "r", encoding="utf-8") as _kf:
        code_src = _kf.read()
    with open(tests_path, "r", encoding="utf-8") as _tf:
        tests_src = _tf.read()

    status_fp = open(status_path, "w", encoding="utf-8")
    _dumps = _json.dumps
    _getrusage = _resource.getrusage
    _r_self = _resource.RUSAGE_SELF
    _r_child = _resource.RUSAGE_CHILDREN
    _is_darwin = _sys.platform == "darwin"
    _format_exc = _traceback.format_exc
    _stderr = _sys.stderr
    _stdout = _sys.stdout
    _os_exit = _os._exit
    _compile = compile
    _exec = exec
    _perm_err = PermissionError
    _getpid = _os.getpid
    _root_pid = _getpid()

    def _peak_rss_bytes() -> int:
        try:
            s_rss = int(_getrusage(_r_self).ru_maxrss)
            c_rss = int(_getrusage(_r_child).ru_maxrss)
            total = s_rss + c_rss
            return total if _is_darwin else total * 1024
        except Exception:
            return 0

    def _write_status(kind: str) -> None:
        try:
            payload = _dumps({"nonce": nonce, "kind": kind, "peak_rss_bytes": _peak_rss_bytes()})
            status_fp.seek(0)
            status_fp.truncate(0)
            status_fp.write(payload)
            status_fp.flush()
            _os.fsync(status_fp.fileno())
        except Exception:
            pass
        finally:
            try:
                status_fp.close()
            except Exception:
                pass

    def _apply_rlimit(res_name: str, limit_val: int) -> None:
        res_id = getattr(_resource, res_name, None)
        if res_id is None:
            return
        try:
            _, hard = _resource.getrlimit(res_id)
            inf = _resource.RLIM_INFINITY
            cap = int(limit_val)
            if hard != inf:
                cap = min(cap, int(hard))
            try:
                _resource.setrlimit(res_id, (cap, cap))
            except (ValueError, OSError):
                _resource.setrlimit(res_id, (cap, hard))
        except (ValueError, OSError, AttributeError):
            pass

    _blocked_events = frozenset({
        "socket.__new__",
        "socket.connect",
        "socket.bind",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyname_ex",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
        "socket.sendto",
        "socket.sendmsg",
        "socket.socketpair",
    })

    def _deny_network(*_args, **_kwargs):
        raise _perm_err("Network access is disabled inside the coding sandbox")

    _orig_socket_cls = getattr(_socket_mod, "socket", object)

    class _BlockedSocket(_orig_socket_cls):  # type: ignore[misc,valid-type]
        def __new__(cls, *_args, **_kwargs):
            raise _perm_err("Network access is disabled inside the coding sandbox")

        def __init__(self, *_args, **_kwargs):
            raise _perm_err("Network access is disabled inside the coding sandbox")

    try:
        setattr(_socket_mod, "socket", _BlockedSocket)
    except Exception:
        pass

    for _attr in (
        "create_connection",
        "create_server",
        "socketpair",
        "fromfd",
        "getaddrinfo",
        "gethostbyname",
        "gethostbyname_ex",
        "gethostbyaddr",
        "getnameinfo",
    ):
        if hasattr(_socket_mod, _attr):
            try:
                setattr(_socket_mod, _attr, _deny_network)
            except Exception:
                pass

    def _audit(event: str, _args) -> None:
        if event in _blocked_events:
            raise _perm_err(f"Network access is disabled inside the coding sandbox ({event})")

    if hasattr(_sys, "addaudithook"):
        _sys.addaudithook(_audit)

    _apply_rlimit("RLIMIT_CPU", max(1, cpu_sec))
    _apply_rlimit("RLIMIT_FSIZE", max(1 << 20, fsize_bytes))
    if mem_bytes is not None:
        _apply_rlimit("RLIMIT_AS", int(mem_bytes))

    ns = {"__name__": "__main__", "__file__": "<candidate>"}
    kind = "unknown"
    try:
        setup_obj = _compile(setup_src, "<setup>", "exec") if setup_src.strip() else None
        code_obj = _compile(code_src, "<candidate>", "exec")
        tests_obj = _compile(tests_src, "<tests>", "exec") if tests_src.strip() else None
    except (SyntaxError, IndentationError, TabError):
        kind = "syntax"
        _stderr.write(_format_exc())
    else:
        try:
            if setup_obj is not None:
                _exec(setup_obj, ns, ns)
            _exec(code_obj, ns, ns)
            if tests_obj is not None:
                _exec(tests_obj, ns, ns)
            kind = "ok"
        except AssertionError:
            kind = "assertion"
            _stderr.write(_format_exc())
        except MemoryError:
            kind = "memory"
            _stderr.write(_format_exc())
        except (ImportError, ModuleNotFoundError):
            kind = "import"
            _stderr.write(_format_exc())
        except (SyntaxError, IndentationError, TabError):
            kind = "syntax"
            _stderr.write(_format_exc())
        except SystemExit as exc:
            kind = "runtime"
            _stderr.write(f"SystemExit({exc.code!r}) raised inside candidate/tests\n")
        except BaseException:
            kind = "runtime"
            _stderr.write(_format_exc())

    try:
        _stdout.flush()
    except Exception:
        pass
    try:
        _stderr.flush()
    except Exception:
        pass
    if _getpid() == _root_pid:
        _write_status(kind)
    _os_exit(0 if kind == "ok" else 1)

_run()
'''


def extract_python_code(text: str) -> str:
    """Strip ``<think>...</think>`` blocks and extract a fenced Python code block or raw body."""
    cleaned = str(text or "")
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    if _THINK_CLOSE_RE.search(cleaned):
        parts = _THINK_CLOSE_RE.split(cleaned)
        cleaned = parts[-1]
    cleaned = _THINK_OPEN_RE.sub("", cleaned)

    m_py = _FENCED_PY_RE.search(cleaned)
    if m_py is not None:
        return m_py.group(1).strip("\r\n")
    m_any = _FENCED_ANY_RE.search(cleaned)
    if m_any is not None:
        return m_any.group(1).strip("\r\n")
    m_open = _FENCED_UNCLOSED_RE.search(cleaned)
    if m_open is not None:
        return m_open.group(1).strip("\r\n")
    return cleaned.strip("\r\n")


def _build_test_source(
    tests: Sequence[str] | str,
    *,
    entry_point: str | None = None,
) -> str:
    if isinstance(tests, str):
        test_src = tests
    elif isinstance(tests, (bytes, bytearray)):
        raise TypeError("tests must be a str or sequence of str, not bytes")
    else:
        test_src = "\n".join(str(t) for t in tests)
    if entry_point is not None:
        ep = str(entry_point).strip()
        if ep:
            if not ep.isidentifier():
                raise ValueError(f"Invalid Python identifier for entry_point: {entry_point!r}")
            has_def_check = re.search(r"^\s*def\s+check\s*\(", test_src, re.M) is not None
            has_call_check = re.search(rf"^\s*check\s*\(\s*{re.escape(ep)}\s*\)", test_src, re.M) is not None
            if has_def_check and not has_call_check:
                test_src = f"{test_src.rstrip()}\n\ncheck({ep})\n"
    return test_src


def _process_group_rss_bytes(pgid: int) -> int | None:
    ps_bin = shutil.which("ps")
    if not ps_bin:
        return None
    try:
        proc = subprocess.run(
            [ps_bin, "-o", "rss=", "-g", str(int(pgid))],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    total_kib = 0
    for line in proc.stdout.splitlines():
        tok = line.strip()
        if not tok:
            continue
        try:
            total_kib += int(tok)
        except ValueError:
            continue
    return total_kib * 1024


def _read_bounded_text(path: Path, max_bytes: int) -> str:
    if max_bytes <= 0 or not path.is_file():
        return ""
    with path.open("rb") as fp:
        raw = fp.read(max_bytes)
    return raw.decode("utf-8", errors="replace")


def _kill_process_group(pid: int) -> None:
    if pid <= 0:
        return
    killpg = getattr(os, "killpg", None)
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    if killpg is not None:
        try:
            killpg(pid, sigkill)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        os.kill(pid, sigkill)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def execute_python_sandbox(
    code: str,
    tests: Sequence[str] | str,
    *,
    timeout_sec: float = DEFAULT_SANDBOX_TIMEOUT_SEC,
    max_memory_bytes: int | None = DEFAULT_SANDBOX_MAX_MEMORY_BYTES,
    max_output_bytes: int = DEFAULT_SANDBOX_MAX_OUTPUT_BYTES,
    python_exe: str | None = None,
    entry_point: str | None = None,
    setup_code: str = "",
) -> dict[str, Any]:
    """Execute Python ``code`` and ``tests`` inside a ``killpg``-isolated temp-dir subprocess.

    Spawns ``[python_exe, "-I", runner]`` with ``start_new_session=True``, a stripped environment
    (no parent secrets, no proxies), blocked ``socket``/audit-hook network calls, and an empty temp
    working directory. ``RLIMIT_CPU``, ``RLIMIT_AS``, and ``RLIMIT_FSIZE`` are applied inside the
    spawned child (wrapped in ``try/except (ValueError, OSError)`` for macOS compatibility) rather
    than via ``preexec_fn`` so the parent never calls ``fork()`` after Metal/ObjC initialization.
    """
    t_lim = float(timeout_sec)
    if not math.isfinite(t_lim) or t_lim <= 0.0:
        raise ValueError(f"timeout_sec must be finite and > 0, got {timeout_sec!r}")
    out_cap = int(max_output_bytes)
    if out_cap < 0:
        raise ValueError(f"max_output_bytes must be >= 0, got {max_output_bytes!r}")
    mem_cap: int | None = None
    if max_memory_bytes is not None:
        mem_cap = int(max_memory_bytes)
        if mem_cap <= 0:
            raise ValueError(f"max_memory_bytes must be > 0 or None, got {max_memory_bytes!r}")

    test_src = _build_test_source(tests, entry_point=entry_point)
    exe = str(python_exe or sys.executable)
    nonce = secrets.token_hex(16)

    with tempfile.TemporaryDirectory(prefix="fs_coding_sb_") as td:
        ctrl_dir = Path(td)
        work_dir = ctrl_dir / "work"
        work_dir.mkdir(mode=0o700)

        runner_path = ctrl_dir / "_runner.py"
        cfg_path = ctrl_dir / "_cfg.json"
        setup_path = ctrl_dir / "_setup.py"
        code_path = ctrl_dir / "_code.py"
        tests_path = ctrl_dir / "_tests.py"
        status_path = ctrl_dir / "_status.json"
        stdout_path = ctrl_dir / "_stdout.log"
        stderr_path = ctrl_dir / "_stderr.log"

        runner_path.write_text(_SANDBOX_RUNNER_SOURCE, encoding="utf-8")
        setup_path.write_text(str(setup_code or ""), encoding="utf-8")
        code_path.write_text(str(code or ""), encoding="utf-8")
        tests_path.write_text(test_src, encoding="utf-8")
        cfg_path.write_text(
            json.dumps(
                {
                    "nonce": nonce,
                    "status_path": str(status_path),
                    "setup_path": str(setup_path),
                    "code_path": str(code_path),
                    "tests_path": str(tests_path),
                    "cpu_sec": max(1, int(math.ceil(t_lim))),
                    "mem_bytes": mem_cap,
                    "fsize_bytes": max(1 << 20, out_cap * 4),
                }
            ),
            encoding="utf-8",
        )

        clean_env = {
            "PATH": "",
            "HOME": str(work_dir),
            "TMPDIR": str(work_dir),
            "TEMP": str(work_dir),
            "TMP": str(work_dir),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONHASHSEED": "0",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "NO_PROXY": "*",
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
        }

        t0 = time.monotonic()
        deadline = t0 + t_lim
        timed_out = False
        killed_memory = False
        returncode: int | None = None
        proc: subprocess.Popen[bytes] | None = None

        with stdout_path.open("wb") as out_fp, stderr_path.open("wb") as err_fp:
            try:
                proc = subprocess.Popen(
                    [exe, "-I", str(runner_path), str(cfg_path)],
                    cwd=str(work_dir),
                    env=clean_env,
                    stdin=subprocess.DEVNULL,
                    stdout=out_fp,
                    stderr=err_fp,
                    start_new_session=True,
                    close_fds=True,
                )
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        timed_out = True
                        break
                    step = 0.02 if (time.monotonic() - t0) < 0.25 else 0.05
                    try:
                        returncode = proc.wait(timeout=min(step, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        if mem_cap is not None:
                            rss = _process_group_rss_bytes(proc.pid)
                            if rss is not None and rss > mem_cap:
                                killed_memory = True
                                break
            finally:
                if proc is not None:
                    _kill_process_group(proc.pid)
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
                    if returncode is None and not timed_out:
                        returncode = proc.returncode

        elapsed = max(0.0, time.monotonic() - t0)
        stdout = _read_bounded_text(stdout_path, out_cap)
        stderr = _read_bounded_text(stderr_path, out_cap)

        status: dict[str, Any] | None = None
        if status_path.is_file():
            try:
                parsed = json.loads(status_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and parsed.get("nonce") == nonce:
                    status = parsed
            except Exception:
                status = None

        passed = False
        error_kind = "unknown"
        sigxcpu = getattr(signal, "SIGXCPU", None)
        sigkill = getattr(signal, "SIGKILL", None)
        if timed_out:
            error_kind = "timeout"
            returncode = None
        elif killed_memory:
            error_kind = "memory"
        elif status is not None:
            peak_rss = int(status.get("peak_rss_bytes") or 0)
            if mem_cap is not None and peak_rss > mem_cap:
                error_kind = "memory"
            else:
                raw_kind = str(status.get("kind") or "unknown")
                if raw_kind == "ok" and returncode == 0:
                    passed = True
                    error_kind = "ok"
                elif raw_kind in CODING_ERROR_KINDS:
                    error_kind = raw_kind
                else:
                    error_kind = "unknown"
        else:
            if sigxcpu is not None and returncode == -int(sigxcpu):
                error_kind = "timeout"
            elif "MemoryError" in stderr or (sigkill is not None and returncode == -int(sigkill) and mem_cap is not None):
                error_kind = "memory"
            elif returncode is not None and returncode >= 0:
                error_kind = "runtime"
            else:
                error_kind = "unknown"

        return {
            "passed": passed,
            "error_kind": error_kind,
            "returncode": returncode,
            "elapsed_sec": elapsed,
            "stdout": stdout,
            "stderr": stderr,
        }


def _assemble_candidate_code(item: Mapping[str, Any], extracted: str) -> str:
    entry_point = str(item.get("entry_point") or "").strip()
    prompt_src = str(item.get("prompt") or "")
    is_completion_style = (
        str(item.get("benchmark") or "") == "humaneval_plus"
        or (bool(entry_point) and re.search(rf"^\s*(?:async\s+)?def\s+{re.escape(entry_point)}\s*\(", prompt_src, re.M) is not None)
    )
    if not is_completion_style or not entry_point:
        return extracted

    defines_fn = re.search(rf"^\s*(?:async\s+)?def\s+{re.escape(entry_point)}\s*\(", extracted, re.M) is not None
    if defines_fn:
        if prompt_src.strip():
            return f"{prompt_src.rstrip()}\n\n{extracted}\n"
        return extracted

    body = extracted
    first_nonempty = next((ln for ln in body.splitlines() if ln.strip()), "")
    if first_nonempty and not first_nonempty[0].isspace():
        body = "\n".join(f"    {ln}" if ln.strip() else "" for ln in body.splitlines())
    sep = "" if (not prompt_src or prompt_src.endswith("\n")) else "\n"
    return f"{prompt_src}{sep}{body}\n"


def format_mbpp_prompt(item: Mapping[str, Any], *, include_first_test: bool = True) -> str:
    """Format an MBPP item into a deterministic prompt exposing the expected signature via its first assert."""
    prompt = str(item.get("prompt") or "").strip()
    tests = item.get("tests") if item.get("tests") is not None else item.get("test_list") or ()
    hint = ""
    if include_first_test and tests and not isinstance(tests, str):
        first = str(tests[0]).strip()
        if first:
            hint = f"\n\nYour code should pass this test:\n```python\n{first}\n```"
    return (
        f"{prompt}{hint}\n\n"
        "Return only the Python function implementation inside a single ```python code block."
    )


def format_humaneval_prompt(item: Mapping[str, Any]) -> str:
    """Format a HumanEval+ item into a deterministic self-contained coding prompt."""
    prompt = str(item.get("prompt") or "")
    return (
        "Complete the following Python function. Return the complete function inside a single ```python code block.\n\n"
        f"```python\n{prompt.rstrip()}\n```"
    )


def evaluate_coding_completions(
    items: Sequence[Mapping[str, Any]],
    completions: Sequence[Mapping[str, Any] | str],
    *,
    timeout_sec: float = DEFAULT_SANDBOX_TIMEOUT_SEC,
    max_memory_bytes: int | None = DEFAULT_SANDBOX_MAX_MEMORY_BYTES,
    max_output_bytes: int = DEFAULT_SANDBOX_MAX_OUTPUT_BYTES,
    think_close_token_id: int | None = None,
    bf16_mean_tokens: float | None = None,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Deterministically evaluate coding completions with ``pass@1``, error taxonomy, and CoT stats.

    When ``think_close_token_id`` is supplied, closure is checked strictly inside generated
    ``completion_ids`` (falling back to generated ``token_ids`` when absent), never ``prompt_ids``.
    """
    n_items = len(items)
    if len(completions) != n_items:
        raise ValueError(f"Mismatched items={n_items} vs completions={len(completions)}")

    taxonomy: dict[str, int] = {k: 0 for k in CODING_ERROR_KINDS}
    if n_items == 0:
        return {
            "pass_at_1": 0.0,
            "n_items": 0,
            "n_passed": 0,
            "error_taxonomy": taxonomy,
            "mean_completion_tokens": None,
            "think_close_rate": None,
            "cot_token_inflation_ratio": None,
            "per_item": [],
        }

    n_passed = 0
    token_counts: list[int] = []
    think_checked = 0
    think_closed = 0
    per_item: list[dict[str, Any]] = []
    close_id = int(think_close_token_id) if think_close_token_id is not None else None

    for idx, (item, comp) in enumerate(zip(items, completions)):
        item_id = str(item.get("id") if item.get("id") is not None else item.get("task_id", idx))
        cids: list[int] | None = None
        if isinstance(comp, Mapping):
            raw_text = str(
                comp["text"]
                if "text" in comp and comp["text"] is not None
                else comp["completion"]
                if "completion" in comp and comp["completion"] is not None
                else comp.get("code") or ""
            )
            raw_cids = comp.get("completion_ids")
            if raw_cids is None and "completion_ids" not in comp:
                raw_cids = comp.get("token_ids")
            if raw_cids is not None:
                cids = [int(t) for t in raw_cids]
                token_counts.append(len(cids))
            elif comp.get("completion_tokens") is not None:
                token_counts.append(int(comp["completion_tokens"]))
        elif isinstance(comp, str):
            raw_text = comp
        else:
            raise TypeError(f"Completion at index {idx} must be str or Mapping, got {type(comp).__name__}")

        if close_id is not None:
            if cids is not None:
                has_think_close: bool | None = close_id in cids
                think_checked += 1
                if has_think_close:
                    think_closed += 1
            else:
                has_think_close = None
        else:
            has_think_close = _THINK_CLOSE_RE.search(raw_text) is not None
            think_checked += 1
            if has_think_close:
                think_closed += 1

        extracted = extract_python_code(raw_text)
        exec_code = _assemble_candidate_code(item, extracted)
        tests = (
            item["tests"]
            if item.get("tests") is not None
            else item["test"]
            if item.get("test") is not None
            else item.get("test_list", ())
        )
        setup_code = str(item.get("test_setup_code") or "")
        entry_point = str(item.get("entry_point") or "").strip() or None

        res = execute_python_sandbox(
            exec_code,
            tests,
            timeout_sec=timeout_sec,
            max_memory_bytes=max_memory_bytes,
            max_output_bytes=max_output_bytes,
            python_exe=python_exe,
            entry_point=entry_point,
            setup_code=setup_code,
        )
        kind = str(res["error_kind"])
        if kind not in taxonomy:
            kind = "unknown"
        taxonomy[kind] += 1
        if res["passed"]:
            n_passed += 1

        per_item.append(
            {
                "id": item_id,
                "passed": bool(res["passed"]),
                "error_kind": kind,
                "returncode": res["returncode"],
                "elapsed_sec": float(res["elapsed_sec"]),
                "completion_tokens": len(cids) if cids is not None else (
                    int(comp["completion_tokens"])
                    if isinstance(comp, Mapping) and comp.get("completion_tokens") is not None
                    else None
                ),
                "has_think_close": has_think_close,
                "stderr": str(res["stderr"]),
            }
        )

    mean_toks: float | None = (
        float(sum(token_counts)) / float(len(token_counts)) if token_counts else None
    )
    think_rate: float | None = (
        float(think_closed) / float(think_checked) if think_checked > 0 else None
    )
    ctir: float | None = None
    if mean_toks is not None and bf16_mean_tokens is not None and float(bf16_mean_tokens) > 0.0:
        ctir = mean_toks / float(bf16_mean_tokens)

    return {
        "pass_at_1": float(n_passed) / float(n_items),
        "n_items": n_items,
        "n_passed": n_passed,
        "error_taxonomy": taxonomy,
        "mean_completion_tokens": mean_toks,
        "think_close_rate": think_rate,
        "cot_token_inflation_ratio": ctir,
        "per_item": per_item,
    }


def _collect_function_ast_dumps(tree: ast.AST) -> tuple[dict[str, str], set[str]]:
    dumps: dict[str, str] = {}
    duplicates: set[str] = set()

    def _visit_body(body: Sequence[ast.stmt], prefix: str) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = f"{prefix}.{stmt.name}" if prefix else stmt.name
                dumped = ast.dump(stmt, include_attributes=False)
                if qname in dumps:
                    duplicates.add(qname)
                else:
                    dumps[qname] = dumped
                _visit_body(stmt.body, qname)
            elif isinstance(stmt, ast.ClassDef):
                qname = f"{prefix}.{stmt.name}" if prefix else stmt.name
                _visit_body(stmt.body, qname)

    if isinstance(tree, ast.Module):
        _visit_body(tree.body, "")
    return dumps, duplicates


def evaluate_protected_patch(
    original_source: str,
    patched_source: str,
    *,
    protected_functions: Sequence[str],
    tests: Sequence[str] | str,
    timeout_sec: float = DEFAULT_SANDBOX_TIMEOUT_SEC,
    max_memory_bytes: int | None = DEFAULT_SANDBOX_MAX_MEMORY_BYTES,
    max_output_bytes: int = DEFAULT_SANDBOX_MAX_OUTPUT_BYTES,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Verify every function in ``protected_functions`` is present and AST-unchanged, then run ``tests``."""
    if isinstance(protected_functions, (str, bytes, bytearray)):
        raise TypeError("protected_functions must be a sequence of function names, not str/bytes")
    orig_tree = ast.parse(str(original_source), filename="<original>")
    orig_dumps, orig_dups = _collect_function_ast_dumps(orig_tree)

    targets = [str(name).strip() for name in protected_functions]
    for name in targets:
        if not name or name not in orig_dumps:
            raise ValueError(f"Protected function {name!r} not found in original_source")
        if name in orig_dups:
            raise ValueError(f"Protected function {name!r} is defined multiple times in original_source")

    try:
        patch_tree = ast.parse(str(patched_source), filename="<patched>")
    except (SyntaxError, IndentationError, TabError) as exc:
        return {
            "passed": False,
            "protected_intact": False,
            "missing_protected": [],
            "modified_protected": [],
            "error_kind": "syntax",
            "execution": None,
            "reason": f"patched_source syntax error: {exc}",
        }

    patch_dumps, patch_dups = _collect_function_ast_dumps(patch_tree)
    missing: list[str] = []
    modified: list[str] = []
    for name in sorted(set(targets)):
        if name not in patch_dumps:
            missing.append(name)
        elif name in patch_dups or patch_dumps[name] != orig_dumps[name]:
            modified.append(name)

    if missing or modified:
        return {
            "passed": False,
            "protected_intact": False,
            "missing_protected": missing,
            "modified_protected": modified,
            "error_kind": "protected_violation",
            "execution": None,
            "reason": f"protected functions violated (missing={missing}, modified={modified})",
        }

    exec_res = execute_python_sandbox(
        patched_source,
        tests,
        timeout_sec=timeout_sec,
        max_memory_bytes=max_memory_bytes,
        max_output_bytes=max_output_bytes,
        python_exe=python_exe,
    )
    return {
        "passed": bool(exec_res["passed"]),
        "protected_intact": True,
        "missing_protected": [],
        "modified_protected": [],
        "error_kind": str(exec_res["error_kind"]),
        "execution": exec_res,
        "reason": None if exec_res["passed"] else str(exec_res["error_kind"]),
    }


def _norm_words(text: str) -> list[str]:
    return _WORD_RE.findall(str(text or "").lower())


def verify_coding_split_disjoint(
    fit_items: Sequence[Mapping[str, Any] | str],
    score_items: Sequence[Mapping[str, Any] | str],
    *,
    ngram_size: int = 13,
    text_fields: Sequence[str] = ("prompt", "code", "canonical_solution"),
    id_field: str = "id",
) -> dict[str, Any]:
    """Check ``cal_fit`` and ``cal_score`` / eval splits for exact, ID, or word n-gram overlap."""
    n = int(ngram_size)
    if n <= 0:
        raise ValueError(f"ngram_size must be >= 1, got {ngram_size!r}")

    def _item_id(it: Mapping[str, Any] | str, idx: int) -> str | None:
        if isinstance(it, Mapping) and it.get(id_field) is not None:
            return str(it[id_field])
        if isinstance(it, Mapping) and it.get("task_id") is not None:
            return str(it["task_id"])
        return None

    def _item_texts(it: Mapping[str, Any] | str) -> list[str]:
        if isinstance(it, str):
            return [it]
        return [str(it[f]) for f in text_fields if it.get(f)]

    fit_ids: set[str] = set()
    fit_exact: set[str] = set()
    fit_ngrams: set[tuple[str, ...]] = set()
    for idx, it in enumerate(fit_items):
        iid = _item_id(it, idx)
        if iid is not None:
            fit_ids.add(iid)
        for txt in _item_texts(it):
            words = _norm_words(txt)
            if not words:
                continue
            fit_exact.add(" ".join(words))
            if len(words) >= n:
                for i in range(len(words) - n + 1):
                    fit_ngrams.add(tuple(words[i : i + n]))

    id_overlaps: list[str] = []
    exact_overlaps: list[str] = []
    ngram_overlaps: list[str] = []
    for idx, it in enumerate(score_items):
        iid = _item_id(it, idx)
        label = iid if iid is not None else f"score_{idx}"
        if iid is not None and iid in fit_ids:
            id_overlaps.append(label)
        hit_exact = False
        hit_ng = False
        for txt in _item_texts(it):
            words = _norm_words(txt)
            if not words:
                continue
            if " ".join(words) in fit_exact:
                hit_exact = True
            if len(words) >= n:
                for i in range(len(words) - n + 1):
                    if tuple(words[i : i + n]) in fit_ngrams:
                        hit_ng = True
                        break
        if hit_exact:
            exact_overlaps.append(label)
        if hit_ng:
            ngram_overlaps.append(label)

    disjoint = not (id_overlaps or exact_overlaps or ngram_overlaps)
    return {
        "disjoint": disjoint,
        "ngram_size": n,
        "n_fit": len(fit_items),
        "n_score": len(score_items),
        "id_overlaps": sorted(set(id_overlaps)),
        "exact_overlaps": sorted(set(exact_overlaps)),
        "ngram_overlaps": sorted(set(ngram_overlaps)),
    }


__all__ = [
    "CODING_ERROR_KINDS",
    "DEFAULT_SANDBOX_MAX_MEMORY_BYTES",
    "DEFAULT_SANDBOX_MAX_OUTPUT_BYTES",
    "DEFAULT_SANDBOX_TIMEOUT_SEC",
    "evaluate_coding_completions",
    "evaluate_protected_patch",
    "execute_python_sandbox",
    "extract_python_code",
    "format_humaneval_prompt",
    "format_mbpp_prompt",
    "verify_coding_split_disjoint",
]
