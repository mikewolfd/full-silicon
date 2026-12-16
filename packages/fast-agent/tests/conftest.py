"""Isolate CPU tests from installed skills and the developer's worker coordinator."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def worker_stub(tmp_path_factory: pytest.TempPathFactory) -> Path:
    worker = tmp_path_factory.mktemp("offline-bin") / "fast-worker"
    worker.write_text(
        "#!/bin/sh\n"
        '[ "$1" = status ] || exit 1\n'
        """echo '{"running":false,"jobs":[]}'\n"""
    )
    worker.chmod(0o700)
    return worker


@pytest.fixture(autouse=True)
def offline_path(monkeypatch: pytest.MonkeyPatch, worker_stub: Path) -> str:
    """Subprocesses inherit PATH. A test's own checkout-local worker still takes precedence."""
    original = os.environ.get("PATH", "")
    monkeypatch.setenv("PATH", str(worker_stub.parent), prepend=os.pathsep)
    return original


@pytest.fixture
def live_worker(monkeypatch: pytest.MonkeyPatch, offline_path: str) -> None:
    monkeypatch.setenv("PATH", offline_path)


@pytest.fixture(autouse=True)
def _hermetic_skill_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default role skills are resolved from the user's skill dirs; tests must not depend on what is installed.

    Live E2E runs keep real discovery so they exercise the operator's actual setup.
    """
    if os.environ.get("FAST_AGENT_LIVE_E2E") == "1":
        return
    import fast_agent.models as models

    monkeypatch.setattr(models, "SKILL_SEARCH_SUBDIRS", ())
    monkeypatch.delenv("FAST_AGENT_SKILL_PATH", raising=False)
