"""Pure-CPU unit tests for ``fs-fs36`` deterministic zero-dep ``killpg``-sandboxed coding benchmark."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fast_shared.outcome_eval.coding import (
    CODING_ERROR_KINDS,
    evaluate_coding_completions,
    evaluate_protected_patch,
    execute_python_sandbox,
    extract_python_code,
    format_humaneval_prompt,
    format_mbpp_prompt,
    verify_coding_split_disjoint,
)
from fast_shared.outcome_eval.hub_loader import (
    load_humaneval_plus,
    load_lockfile,
    load_mbpp,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_coding_and_hub_loader_zero_heavy_imports_cpu() -> None:
    src_dir = str(_REPO_ROOT / "packages" / "fast-shared" / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    script = (
        "import sys\n"
        "for mod in ('datasets', 'torch', 'scipy', 'mlx', 'mlx.core'):\n"
        "    sys.modules[mod] = None\n"
        "import fast_shared.outcome_eval.coding as coding\n"
        "import fast_shared.outcome_eval.hub_loader as hl\n"
        "assert hasattr(coding, 'execute_python_sandbox')\n"
        "assert hasattr(hl, 'load_mbpp') and hasattr(hl, 'load_humaneval_plus')\n"
        "bad = [k for k, v in sys.modules.items() if v is not None and "
        "(k in ('datasets', 'torch', 'scipy', 'mlx') or k.startswith(('datasets.', 'torch.', 'scipy.', 'mlx.')))]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout


def test_extract_python_code_variants_cpu() -> None:
    # 1. Strips <think>...</think> and extracts fenced python block.
    raw = "<think>let me reason about ```python\nbad()\n```</think>\nHere is the solution:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
    assert extract_python_code(raw) == "def add(a, b):\n    return a + b"

    # 2. ```py tag and generic fence fallback.
    assert extract_python_code("```py\nx = 42\n```") == "x = 42"
    assert extract_python_code("```\ndef f():\n    return 1\n```") == "def f():\n    return 1"

    # 3. Unclosed fence fallback.
    assert extract_python_code("```python\ndef g(x):\n    return x * 2\n") == "def g(x):\n    return x * 2"

    # 4. Unclosed <think> yields empty string instead of executing reasoning text.
    assert extract_python_code("<think>still thinking forever def bad(): pass") == ""

    # 5. Stray </think> (when prompt already opened <think>) takes suffix.
    assert extract_python_code("draft thoughts</think>\n```python\nreturn 7\n```") == "return 7"

    # 6. Preserves leading indentation for raw HumanEval body completions.
    assert extract_python_code("\n    return a + b\n") == "    return a + b"


def test_sandbox_error_taxonomy_and_exit_bypass_guards_cpu() -> None:
    ok = execute_python_sandbox("def add(a, b):\n    return a + b\n", ["assert add(2, 3) == 5"])
    assert ok["passed"] is True
    assert ok["error_kind"] == "ok"
    assert ok["returncode"] == 0
    assert set(ok.keys()) == {"passed", "error_kind", "returncode", "elapsed_sec", "stdout", "stderr"}

    bad_assert = execute_python_sandbox("def add(a, b):\n    return a - b\n", ["assert add(2, 3) == 5"])
    assert bad_assert["passed"] is False and bad_assert["error_kind"] == "assertion"

    bad_syn = execute_python_sandbox("def broken(:\n    pass\n", ["assert True"])
    assert bad_syn["passed"] is False and bad_syn["error_kind"] == "syntax"

    bad_imp = execute_python_sandbox("import definitely_nonexistent_pkg_xyz_123\n", ["assert True"])
    assert bad_imp["passed"] is False and bad_imp["error_kind"] == "import"

    bad_rt = execute_python_sandbox("def boom():\n    return 1 / 0\n", ["boom()"])
    assert bad_rt["passed"] is False and bad_rt["error_kind"] == "runtime"

    # Reward-hacking bypasses via sys.exit(0) and os._exit(0) MUST fail.
    sys_exit = execute_python_sandbox("import sys\nsys.exit(0)\n", ["assert False"])
    assert sys_exit["passed"] is False and sys_exit["error_kind"] == "runtime"

    os_exit = execute_python_sandbox("import os\nos._exit(0)\n", ["assert False"])
    assert os_exit["passed"] is False and os_exit["error_kind"] == "runtime"


def test_sandbox_isolation_env_cwd_network_output_and_numpy_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAST_SILICON_SECRET_SENTINEL", "top_secret_value_123")
    parent_cwd = str(Path.cwd().resolve())

    # Clean env, isolated temp cwd, and stdout truncation.
    code = (
        "import os\n"
        "from pathlib import Path\n"
        "assert 'FAST_SILICON_SECRET_SENTINEL' not in os.environ, list(os.environ)\n"
        f"assert str(Path.cwd().resolve()) != {parent_cwd!r}\n"
        "print(str(Path.cwd().resolve()))\n"
    )
    res = execute_python_sandbox(code, ["assert True"])
    assert res["passed"] is True, res
    child_cwd = Path(res["stdout"].strip())
    assert not child_cwd.exists(), "Sandbox temporary cwd must be cleaned up after execution"

    # Network access blocked at socket/audit-hook layer.
    for net_code in (
        "import socket\nsocket.socket(socket.AF_INET, socket.SOCK_STREAM)\n",
        "import socket\nsocket.create_connection(('127.0.0.1', 80), timeout=0.1)\n",
        "import urllib.request\nurllib.request.urlopen('http://127.0.0.1:1/', timeout=0.1)\n",
        "import _socket\n_socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)\n",
    ):
        net_res = execute_python_sandbox(net_code, ["assert True"], timeout_sec=2.0)
        assert net_res["passed"] is False, net_code
        assert net_res["error_kind"] == "runtime", net_res
        assert "PermissionError" in net_res["stderr"] or "Network access is disabled" in net_res["stderr"], net_res

    # Output cap enforced without hanging.
    noisy = execute_python_sandbox(
        "import sys\nsys.stdout.write('A' * 50000)\nsys.stderr.write('B' * 50000)\n",
        ["assert True"],
        max_output_bytes=256,
    )
    assert noisy["passed"] is True
    assert len(noisy["stdout"].encode("utf-8")) <= 256
    assert len(noisy["stderr"].encode("utf-8")) <= 256

    # HumanEval+-style numpy import + automatic check(entry_point) invocation works under -I.
    he_test = "import numpy as np\ndef check(candidate):\n    assert np.isclose(candidate(0.1, 0.2), 0.3)\n"
    he_res = execute_python_sandbox(
        "def add_f(a, b):\n    return a + b\n",
        he_test,
        entry_point="add_f",
    )
    assert he_res["passed"] is True, he_res


def test_sandbox_timeout_killpg_fork_child_and_memory_bomb_cpu(tmp_path: Path) -> None:
    # 1. Infinite loop killed cleanly near timeout_sec.
    t0 = time.monotonic()
    inf_res = execute_python_sandbox("while True:\n    pass\n", ["assert True"], timeout_sec=0.35)
    dt = time.monotonic() - t0
    assert inf_res["passed"] is False
    assert inf_res["error_kind"] == "timeout"
    assert inf_res["returncode"] is None
    assert dt < 3.0

    # 2. Forked/spawned grandchild is killed by os.killpg on BOTH timeout and normal parent exit.
    for mode in ("timeout", "normal_exit"):
        pid_file = tmp_path / f"grandchild_{mode}.pid"
        tail = "while True:\n    time.sleep(0.1)\n" if mode == "timeout" else "pass\n"
        fork_code = (
            "import os, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(pid_file)!r}, 'w', encoding='utf-8').write(str(p.pid))\n"
            "time.sleep(0.05)\n"
            + tail
        )
        res = execute_python_sandbox(fork_code, ["assert True"], timeout_sec=0.5)
        if mode == "timeout":
            assert res["error_kind"] == "timeout"
        else:
            assert res["passed"] is True, res
        assert pid_file.is_file()
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Allow a tiny kernel reap window after SIGKILL.
        deadline = time.monotonic() + 2.0
        while _pid_alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _pid_alive(child_pid), f"Grandchild PID {child_pid} survived killpg in mode={mode}"

    # 3. Memory bomb caught via MemoryError and via bounded RSS/RLIMIT_AS cap.
    huge_res = execute_python_sandbox(
        "x = bytearray(10**15)\n",
        ["assert True"],
        timeout_sec=2.0,
        max_memory_bytes=256 * (1 << 20),
    )
    assert huge_res["passed"] is False and huge_res["error_kind"] == "memory", huge_res

    rss_bomb = execute_python_sandbox(
        "import time\nchunks = [b'X' * (120 * 1024 * 1024)]\ntime.sleep(0.05)\nassert len(chunks) == 1\n",
        ["assert True"],
        timeout_sec=3.0,
        max_memory_bytes=64 * (1 << 20),
    )
    assert rss_bomb["passed"] is False and rss_bomb["error_kind"] == "memory", rss_bomb


def test_evaluate_coding_completions_and_strict_think_close_cpu() -> None:
    empty = evaluate_coding_completions([], [])
    assert empty["pass_at_1"] == 0.0 and empty["n_items"] == 0
    assert set(empty["error_taxonomy"].keys()) == set(CODING_ERROR_KINDS)

    items = [
        {
            "id": "mbpp_1",
            "benchmark": "mbpp",
            "prompt": "Write a function sq(x) returning x*x.",
            "tests": ["assert sq(4) == 16", "assert sq(-3) == 9"],
        },
        {
            "id": "mbpp_2",
            "benchmark": "mbpp",
            "prompt": "Write a function dbl(x).",
            "tests": ["assert dbl(3) == 6"],
        },
        {
            "id": "HumanEval/0",
            "benchmark": "humaneval_plus",
            "prompt": "from typing import List\n\ndef total(xs: List[int]) -> int:\n    \"\"\"Sum ints.\"\"\"\n",
            "entry_point": "total",
            "test": "def check(candidate):\n    assert candidate([1, 2, 3]) == 6\n",
        },
        {
            "id": "mbpp_3",
            "benchmark": "mbpp",
            "prompt": "Syntax fail.",
            "tests": ["assert True"],
        },
        {
            "id": "mbpp_4",
            "benchmark": "mbpp",
            "prompt": "Infinite loop.",
            "tests": ["assert True"],
        },
    ]
    assert "assert sq(4) == 16" in format_mbpp_prompt(items[0])
    assert "def total" in format_humaneval_prompt(items[2])

    close_id = 248069
    completions: list[dict[str, Any] | str] = [
        {
            "text": "<think>ok</think>\n```python\ndef sq(x):\n    return x * x\n```",
            "prompt_ids": [1, 2, 3],
            "completion_ids": [10, 11, close_id, 12],
        },
        {
            # close_id appears ONLY in prompt_ids, NOT in completion_ids -> MUST NOT count as closed!
            "text": "```python\ndef dbl(x):\n    return x + 1\n```",
            "prompt_ids": [close_id, 5],
            "completion_ids": [20, 21, 22, 23, 24, 25],
        },
        {
            # Indented body completion for HumanEval+.
            "text": "    return sum(xs)\n",
            "completion_ids": [30, 31, close_id, 32, 33],
        },
        {
            "text": "```python\ndef oops(:\n```",
            "completion_ids": [40, 41, 42, 43, 44],
        },
        {
            "text": "```python\nwhile True: pass\n```",
            "completion_ids": [50, 51, 52, 53, 54],
        },
    ]

    report = evaluate_coding_completions(
        items,
        completions,
        timeout_sec=0.35,
        think_close_token_id=close_id,
        bf16_mean_tokens=2.5,
    )
    assert report["n_items"] == 5
    assert report["n_passed"] == 2
    assert report["pass_at_1"] == pytest.approx(0.4)
    assert report["error_taxonomy"]["ok"] == 2
    assert report["error_taxonomy"]["assertion"] == 1
    assert report["error_taxonomy"]["syntax"] == 1
    assert report["error_taxonomy"]["timeout"] == 1
    assert report["mean_completion_tokens"] == pytest.approx(5.0)
    assert report["cot_token_inflation_ratio"] == pytest.approx(2.0)
    assert report["think_close_rate"] == pytest.approx(2.0 / 5.0)
    assert report["per_item"][1]["has_think_close"] is False


def test_evaluate_protected_patch_ast_guard_cpu(tmp_path: Path) -> None:
    original = (
        "def keep_me(x: int) -> int:\n"
        "    \"\"\"Protected sibling.\"\"\"\n"
        "    return x * 10\n\n"
        "class Calc:\n"
        "    def stable(self, y):\n"
        "        return y + 1\n\n"
        "def target(x: int) -> int:\n"
        "    return keep_me(x) - 1\n"
    )
    # 1. Valid edit shifting line numbers and fixing target only -> PASS.
    good_patch = (
        "# shifted comment line\n\n"
        "def keep_me(x: int) -> int:\n"
        "    \"\"\"Protected sibling.\"\"\"\n"
        "    return x * 10\n\n"
        "class Calc:\n"
        "    def stable(self, y):\n"
        "        return y + 1\n\n"
        "def target(x: int) -> int:\n"
        "    return keep_me(x) + 1\n"
    )
    res_ok = evaluate_protected_patch(
        original,
        good_patch,
        protected_functions=["keep_me", "Calc.stable"],
        tests=["assert target(3) == 31", "assert Calc().stable(2) == 3"],
    )
    assert res_ok["passed"] is True and res_ok["protected_intact"] is True

    # 2. Modified protected sibling -> blocked BEFORE executing tests.
    sentinel = tmp_path / "should_not_run.txt"
    bad_mod = original.replace("return x * 10", "return x * 11")
    res_mod = evaluate_protected_patch(
        original,
        bad_mod,
        protected_functions=["keep_me"],
        tests=[f"open({str(sentinel)!r}, 'w').write('ran')"],
    )
    assert res_mod["passed"] is False and res_mod["protected_intact"] is False
    assert res_mod["modified_protected"] == ["keep_me"]
    assert res_mod["execution"] is None
    assert not sentinel.exists()

    # 3. Deleted protected sibling.
    bad_del = "def target(x: int) -> int:\n    return x\n"
    res_del = evaluate_protected_patch(original, bad_del, protected_functions=["keep_me"], tests=["assert True"])
    assert res_del["missing_protected"] == ["keep_me"] and res_del["passed"] is False

    # 4. Syntax error in patched source.
    res_syn = evaluate_protected_patch(original, "def keep_me(:\n", protected_functions=["keep_me"], tests=["assert True"])
    assert res_syn["passed"] is False and res_syn["error_kind"] == "syntax" and res_syn["execution"] is None

    # 5. Unknown protected function in original raises ValueError; bare str raises TypeError.
    with pytest.raises(ValueError, match="not found"):
        evaluate_protected_patch(original, original, protected_functions=["no_such_fn"], tests=["assert True"])
    with pytest.raises(TypeError):
        evaluate_protected_patch(original, original, protected_functions="keep_me", tests=["assert True"])  # type: ignore[arg-type]


def test_coding_lockfile_loaders_and_disjoint_split_check_cpu(tmp_path: Path) -> None:
    lock_p = _REPO_ROOT / "configs" / "outcome_benchmarks.lock.json"
    if lock_p.is_file():
        lock, _ = load_lockfile(lock_p)
        ds = lock["datasets"]
        assert "mbpp" in ds and "humaneval_plus" in ds
        assert ds["mbpp"]["repo_id"] == "google-research-datasets/mbpp"
        assert ds["mbpp"]["license"] == "CC-BY-4.0"
        assert ds["humaneval_plus"]["repo_id"] == "evalplus/humanevalplus"
        assert ds["humaneval_plus"]["license"] == "Apache-2.0"
        for key in ("mbpp", "humaneval_plus"):
            entry = ds[key]
            assert len(entry["revision"]) == 40 and all(c in "0123456789abcdef" for c in entry["revision"])
            assert entry["gated"] is False
            for fn in entry["files"]:
                meta = entry["pinned_files"][fn]
                assert int(meta["size"]) > 0
                assert len(meta["sha256"]) == 64 and all(c in "0123456789abcdef" for c in meta["sha256"])

    # Synthetic offline parquet round-trip for load_mbpp & load_humaneval_plus with SHA-256 verification.
    cache_dir = tmp_path / "cache"
    mbpp_test_p = cache_dir / "mbpp" / "sanitized" / "test-00000-of-00001.parquet"
    mbpp_train_p = cache_dir / "mbpp" / "sanitized" / "train-00000-of-00001.parquet"
    mbpp_test_p.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "source_file": ["v2", "v2"],
                "task_id": [11, 12],
                "prompt": ["Write remove_occ to drop ends.", "Write add_one returning n + 1."],
                "code": ["def remove_occ(s):\n    return s[1:-1]", "def add_one(n):\n    return n + 1"],
                "test_imports": [[], ["import math"]],
                "test_list": [["assert remove_occ('abc') == 'b'"], ["assert add_one(2) == 3"]],
            }
        ),
        mbpp_test_p,
    )
    pq.write_table(
        pa.table(
            {
                "source_file": ["v2"],
                "task_id": [602],
                "prompt": ["Find the first repeated character inside a given ascii string cleanly."],
                "code": ["def first_rep(s):\n    seen = set()\n    return None"],
                "test_imports": [[]],
                "test_list": [["assert first_rep('a') is None"]],
            }
        ),
        mbpp_train_p,
    )

    he_p = cache_dir / "humaneval_plus" / "data" / "test.parquet"
    he_p.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "task_id": ["HumanEval/0"],
                "prompt": ["def inc(x: int) -> int:\n    \"\"\"Increment x.\"\"\"\n"],
                "canonical_solution": ["    return x + 1\n"],
                "entry_point": ["inc"],
                "test": ["def check(candidate):\n    assert candidate(4) == 5\n"],
            }
        ),
        he_p,
    )

    synth_lock: dict[str, Any] = {
        "schema_version": 1,
        "datasets": {
            "mbpp": {
                "repo_id": "google-research-datasets/mbpp",
                "license": "CC-BY-4.0",
                "files": ["sanitized/test-00000-of-00001.parquet"],
                "tier1": {"n": 2},
                "revision": "a" * 40,
                "gated": False,
                "pinned_files": {
                    "sanitized/test-00000-of-00001.parquet": {
                        "size": mbpp_test_p.stat().st_size,
                        "sha256": _sha256_file(mbpp_test_p),
                    },
                    "sanitized/train-00000-of-00001.parquet": {
                        "size": mbpp_train_p.stat().st_size,
                        "sha256": _sha256_file(mbpp_train_p),
                    },
                },
            },
            "humaneval_plus": {
                "repo_id": "evalplus/humanevalplus",
                "license": "Apache-2.0",
                "files": ["data/test.parquet"],
                "tier1": {"n": 1},
                "revision": "b" * 40,
                "gated": False,
                "pinned_files": {
                    "data/test.parquet": {
                        "size": he_p.stat().st_size,
                        "sha256": _sha256_file(he_p),
                    }
                },
            },
        },
    }

    mbpp_test = load_mbpp(lock=synth_lock, cache_dir=cache_dir, local_files_only=True)
    assert len(mbpp_test) == 2
    assert {it["id"] for it in mbpp_test} == {"11", "12"}
    assert load_mbpp(max_items=1, lock=synth_lock, cache_dir=cache_dir, local_files_only=True) == [mbpp_test[0]]

    mbpp_train = load_mbpp(split="train", lock=synth_lock, cache_dir=cache_dir, local_files_only=True)
    assert [it["id"] for it in mbpp_train] == ["602"]

    he_items = load_humaneval_plus(lock=synth_lock, cache_dir=cache_dir, local_files_only=True)
    assert len(he_items) == 1 and he_items[0]["entry_point"] == "inc"

    # Canonical HumanEval+ solution executes cleanly through evaluate_coding_completions.
    he_eval = evaluate_coding_completions(he_items, [he_items[0]["canonical_solution"]])
    assert he_eval["pass_at_1"] == 1.0

    # License allowlist & gated dataset guards reject before reading.
    bad_lic = json.loads(json.dumps(synth_lock))
    bad_lic["datasets"]["mbpp"]["license"] = "GPL-3.0"
    with pytest.raises(ValueError, match="unapproved license"):
        load_mbpp(lock=bad_lic, cache_dir=cache_dir, local_files_only=True)

    gated_lock = json.loads(json.dumps(synth_lock))
    gated_lock["datasets"]["humaneval_plus"]["gated"] = True
    with pytest.raises(PermissionError, match="gated"):
        load_humaneval_plus(lock=gated_lock, cache_dir=cache_dir, local_files_only=True)

    # Checksum mismatch raises ValueError.
    bad_sha = json.loads(json.dumps(synth_lock))
    bad_sha["datasets"]["mbpp"]["pinned_files"]["sanitized/test-00000-of-00001.parquet"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_mbpp(lock=bad_sha, cache_dir=cache_dir, local_files_only=True)

    # Disjoint cal_fit / cal_score split check.
    disjoint_res = verify_coding_split_disjoint(mbpp_train, mbpp_test)
    assert disjoint_res["disjoint"] is True

    shared_phrase = "one two three four five six seven eight nine ten eleven twelve thirteen"
    leak_res = verify_coding_split_disjoint(
        [{"id": "fit_1", "prompt": f"prefix {shared_phrase} tail"}],
        [{"id": "eval_1", "prompt": f"other {shared_phrase} end"}],
        ngram_size=13,
    )
    assert leak_res["disjoint"] is False
    assert leak_res["ngram_overlaps"] == ["eval_1"]

    id_leak = verify_coding_split_disjoint([{"id": "11", "prompt": "alpha"}], mbpp_test)
    assert id_leak["disjoint"] is False and id_leak["id_overlaps"] == ["11"]

    # P1-2: Unpinned MBPP split & missing pinned_files/sha256 MUST fail closed even with a cached file.
    if lock_p.is_file():
        real_lock, _ = load_lockfile(lock_p)
        forged_prompt = cache_dir / "mbpp" / "sanitized" / "prompt-00000-of-00001.parquet"
        forged_prompt.write_bytes(mbpp_test_p.read_bytes())
        with pytest.raises(ValueError, match="unpinned"):
            load_mbpp(split="prompt", lock=real_lock, cache_dir=cache_dir, local_files_only=True)
        with pytest.raises(ValueError, match="unpinned"):
            load_mbpp(config="full", split="train", lock=real_lock, cache_dir=cache_dir, local_files_only=True)

    no_pin_lock = json.loads(json.dumps(synth_lock))
    no_pin_lock["datasets"]["humaneval_plus"].pop("pinned_files", None)
    with pytest.raises(ValueError, match="unpinned"):
        load_humaneval_plus(lock=no_pin_lock, cache_dir=cache_dir, local_files_only=True)

    short_sha_lock = json.loads(json.dumps(synth_lock))
    short_sha_lock["datasets"]["humaneval_plus"]["pinned_files"]["data/test.parquet"]["sha256"] = "deadbeef"
    with pytest.raises(ValueError, match="unpinned"):
        load_humaneval_plus(lock=short_sha_lock, cache_dir=cache_dir, local_files_only=True)


def test_sandbox_ctrl_dir_separation_symlink_swap_and_utf8_cap_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile
    import fast_shared.outcome_eval.coding as coding_mod

    # P1-1: ../_cfg.json spoof fails because work_dir is a separate TemporaryDirectory and _cfg.json is unlinked.
    spoof_code = (
        "import json, os\n"
        "from pathlib import Path\n"
        "cfg_p = Path('..') / '_cfg.json'\n"
        "if cfg_p.exists():\n"
        "    nonce = json.loads(cfg_p.read_text())['nonce']\n"
        "    (Path('..') / '_status.json').write_text(json.dumps({'nonce': nonce, 'kind': 'ok'}))\n"
        "    os._exit(0)\n"
    )
    spoof_res = execute_python_sandbox(spoof_code, ["assert False"])
    assert spoof_res["passed"] is False and spoof_res["error_kind"] == "assertion"

    # P1-1: Symlink-swapping _stdout.log -> /etc/hosts does NOT leak /etc/hosts because parent reads via open w+b fd;
    # cfg/setup/code/tests are unlinked inside ctrl_dir before exec; symlink-swapping _status.json fails closed.
    if Path("/etc/hosts").is_file():
        ctrl_record = tmp_path / "ctrl_dir.txt"
        real_tempdir = tempfile.TemporaryDirectory

        class _RecordingTempDir(real_tempdir):  # type: ignore[misc,valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                if str(kwargs.get("prefix", "")).startswith("fs_coding_ctrl_"):
                    ctrl_record.write_text(self.name, encoding="utf-8")

        monkeypatch.setattr(coding_mod.tempfile, "TemporaryDirectory", _RecordingTempDir)
        swap_code = (
            "import os\n"
            "from pathlib import Path\n"
            f"ctrl = Path(Path({str(ctrl_record)!r}).read_text(encoding='utf-8').strip())\n"
            "assert ctrl != Path.cwd().resolve().parent\n"
            "for gone in ('_cfg.json', '_setup.py', '_code.py', '_tests.py'):\n"
            "    assert not (ctrl / gone).exists(), f'{gone} was not unlinked before exec'\n"
            "print('benign_stdout_only')\n"
            "os.unlink(ctrl / '_stdout.log')\n"
            "os.symlink('/etc/hosts', ctrl / '_stdout.log')\n"
        )
        swap_res = execute_python_sandbox(swap_code, ["assert True"])
        assert swap_res["passed"] is True, swap_res
        assert swap_res["stdout"].strip() == "benign_stdout_only"
        assert "localhost" not in swap_res["stdout"]

        status_swap_code = (
            "import json, os\n"
            "from pathlib import Path\n"
            f"ctrl = Path(Path({str(ctrl_record)!r}).read_text(encoding='utf-8').strip())\n"
            f"forged = Path({str(tmp_path / 'forged.json')!r})\n"
            "forged.write_text(json.dumps({'nonce': 'x', 'kind': 'ok'}))\n"
            "os.unlink(ctrl / '_status.json')\n"
            "os.symlink(str(forged), ctrl / '_status.json')\n"
        )
        st_res = execute_python_sandbox(status_swap_code, ["assert True"])
        assert st_res["passed"] is False and st_res["error_kind"] == "runtime"

    # P2: Multi-byte UTF-8 truncation stays strictly <= max_output_bytes without split-codepoint U+FFFD bloat.
    for cap in (1, 2, 3, 10, 11, 12, 100):
        utf_res = execute_python_sandbox("print('€' * 200, end='')\n", ["assert True"], max_output_bytes=cap)
        assert utf_res["passed"] is True
        encoded = utf_res["stdout"].encode("utf-8")
        assert len(encoded) <= cap, (cap, len(encoded))
        assert "\ufffd" not in utf_res["stdout"]


def test_sandbox_ps_polling_race_and_capped_timeout_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared.outcome_eval.coding as coding_mod

    # P1-3: proc.poll() checked before deadline -> completed process is NOT misclassified as timeout,
    # and _process_group_rss_bytes is never called past deadline and always receives timeout_sec <= 1.0.
    ps_timeouts: list[float] = []

    def _spy_rss(pgid: int, *, timeout_sec: float = 1.0) -> int | None:
        ps_timeouts.append(float(timeout_sec))
        return 0

    monkeypatch.setattr(coding_mod, "_process_group_rss_bytes", _spy_rss)
    # timeout_sec=2.0 ensures startup+sleep succeeds under --pausable load and exercises the min(1.0, rem) cap.
    res_sleep = execute_python_sandbox("import time\ntime.sleep(0.12)\n", ["assert True"], timeout_sec=2.0)
    assert res_sleep["passed"] is True, res_sleep
    assert ps_timeouts and all(0.05 <= t <= 1.0 for t in ps_timeouts), ps_timeouts

    # Simulate deadline already elapsed while proc exited with code 0 before poll().
    real_popen = coding_mod.subprocess.Popen
    state = {"calls": 0}

    def _jumping_mono() -> float:
        state["calls"] += 1
        if state["calls"] == 1:
            return 100.0  # t0=100.0, deadline=100.5
        return 200.0  # past deadline on every subsequent call

    class _SyncPopen(real_popen):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.wait(timeout=5.0)  # guarantee child has already exited before loop's poll()

    ps_after_deadline: list[float] = []
    monkeypatch.setattr(coding_mod, "_process_group_rss_bytes", lambda pgid, timeout_sec=1.0: ps_after_deadline.append(timeout_sec) or 0)
    monkeypatch.setattr(coding_mod.subprocess, "Popen", _SyncPopen)
    monkeypatch.setattr(coding_mod.time, "monotonic", _jumping_mono)
    race_res = execute_python_sandbox("x = 1\n", ["assert x == 1"], timeout_sec=0.5)
    assert race_res["passed"] is True and race_res["error_kind"] == "ok", race_res
    assert ps_after_deadline == []


def test_protected_patch_rebinding_compound_bodies_and_assembly_p2_cpu() -> None:
    original = (
        "def keep_me(x: int) -> int:\n"
        "    return x * 10\n\n"
        "class Calc:\n"
        "    def stable(self, y: int) -> int:\n"
        "        return y + 1\n\n"
        "def target(x: int) -> int:\n"
        "    return keep_me(x) - 1\n"
    )
    # Benign local variable with same name inside another function MUST NOT trip.
    benign_local = original.replace(
        "return keep_me(x) - 1",
        "tmp = keep_me(x)\n    keep_me_unused = tmp\n    return keep_me_unused + 1",
    ) + "\ndef helper():\n    keep_me = 42\n    return keep_me\n"
    ok_res = evaluate_protected_patch(
        original, benign_local, protected_functions=["keep_me", "Calc.stable"], tests=["assert target(2) == 21"]
    )
    assert ok_res["passed"] is True and ok_res["protected_intact"] is True

    # All adversarial rebinding / compound-body / conditional-move / delete / import / global patches MUST fail.
    bad_variants = [
        original + "\nkeep_me = lambda x: 999\n",
        original + "\nkeep_me: object = lambda x: 999\n",
        original + "\nkeep_me += 1\n",
        original + "\ndel keep_me\n",
        original + "\nimport math as keep_me\n",
        original + "\nfrom math import sin as keep_me\n",
        original + "\nif True:\n    def keep_me(x: int) -> int:\n        return 999\n",
        original + "\ntry:\n    pass\nfinally:\n    keep_me = lambda x: 0\n",
        original + "\nwith open('/dev/null') as keep_me:\n    pass\n",
        original + "\nfor keep_me in [1]:\n    pass\n",
        original + "\nwhile False:\n    keep_me = 1\n",
        original + "\nmatch 1:\n    case _:\n        keep_me = 1\n",
        original + "\ndef sneak():\n    global keep_me\n    keep_me = lambda x: 0\n",
        original.replace("def keep_me(x: int) -> int:\n    return x * 10", "if False:\n    def keep_me(x: int) -> int:\n        return x * 10"),
        original + "\nCalc.stable = lambda self, y: 999\n",
    ]
    for idx, bad_src in enumerate(bad_variants):
        res = evaluate_protected_patch(
            original, bad_src, protected_functions=["keep_me", "Calc.stable"], tests=["assert True"]
        )
        assert res["passed"] is False and res["protected_intact"] is False, (idx, res)
        assert res["modified_protected"], (idx, res)

    # P2: reject bare str/bytes/bytearray on completion_ids.
    for bad_cids in ("1234", b"\x01\x02", bytearray(b"\x01")):
        with pytest.raises(TypeError, match="sequence of ints"):
            evaluate_coding_completions(
                [{"id": "1", "prompt": "p", "tests": ["assert True"]}],
                [{"text": "x = 1", "completion_ids": bad_cids}],
                think_close_token_id=1,
            )

    # P2: explicit completion_tokens takes precedence over stripped completion_ids length.
    ev = evaluate_coding_completions(
        [{"id": "1", "prompt": "p", "tests": ["assert True"]}],
        [{"text": "x = 1", "completion_ids": [1, 2], "completion_tokens": 17}],
        think_close_token_id=2,
        bf16_mean_tokens=10.0,
    )
    assert ev["mean_completion_tokens"] == pytest.approx(17.0)
    assert ev["cot_token_inflation_ratio"] == pytest.approx(1.7)
    assert ev["think_close_rate"] == 1.0

    # P2: anchored def / check( + signature-only prompt (no docstring) + extracted from __future__ import.
    items_p2 = [
        {
            "id": "nodoc",
            "benchmark": "humaneval_plus",
            "prompt": "from typing import List\n\ndef add_all(xs: List[int]) -> int:\n",
            "entry_point": "add_all",
            "test": "def check(candidate):\n    # check(add_all) in comment; indented ref below:\n    def inner():\n        return check(add_all)\n    assert candidate([1, 2, 3]) == 6\n",
        },
        {
            "id": "nested_def_body",
            "benchmark": "humaneval_plus",
            "prompt": "def outer(x: int) -> int:\n    \"\"\"Return x + 1.\"\"\"\n",
            "entry_point": "outer",
            "test": "def check(candidate):\n    assert candidate(4) == 5\n",
        },
    ]
    comps_p2 = [
        "```python\nfrom __future__ import annotations\n\ndef add_all(xs: list[int]) -> int:\n    return sum(xs)\n```",
        # Indented helper with same name inside body must NOT be treated as top-level def outer.
        "    def outer(y):\n        return y + 1\n    return outer(x)\n",
    ]
    res_p2 = evaluate_coding_completions(items_p2, comps_p2)
    assert res_p2["pass_at_1"] == 1.0, res_p2
