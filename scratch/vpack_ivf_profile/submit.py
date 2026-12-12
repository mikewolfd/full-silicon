"""Run from 7f8ee51d checkout root, with disjoint_inputs staged next to this script."""

from pathlib import Path
import subprocess
import sys
from uuid import UUID

here = Path(__file__).parent.relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__).parent
phase, key, *chips = sys.argv[1:]
assert phase in ("build", "serve", "check")
UUID(key)
native = here / "native_source.py"
source = subprocess.check_output(["git", "show", "ea31dc38:packages/fast-shared/src/fast_shared/vpack_ivf.py"])
# Use the baseline writer, which was later moved into retrieval_index. Read-only search never writes.
assert not native.exists()
native.write_bytes(
    source.replace(b"    _write_aligned_shard,\n", b"").replace(
        b"from .retrieval_index import (",
        b"from .vpack_ivf import _write_aligned_shard\nfrom .retrieval_index import (",
    )
)
try:
    for chip in chips or ["M5", "M4 Pro"]:
        cmd = [
            ".venv/bin/fast-worker",
            "submit",
            "--profile",
            "bench",
            "--queue",
            "vc72-cpu",
            "--workload-class",
            "cpu_compute",
            "--cpu-cores",
            "4",
            "--cpu-threads",
            "4",
            "--quiesce",
            "headroom",
            "--mem-gb",
            "14",
            "--est-sec",
            "8" if phase == "check" else "180",
            "--timeout-sec",
            "1200",
            "--sync",
            "bundle",
            "--cwd",
            str(Path.cwd()),
            "--token-file",
            str(Path.home() / ".local/state/fast-worker/token"),
            "--require",
            "chip=" + chip,
            "--artifact",
            "result.json",
            "--label",
            "ivf-" + phase + "-" + chip.replace(" ", ""),
        ]
        for pattern in (
            "scripts/bench_vpack*.py",
            "scripts/bench_lib/*.py",
            "packages/fast-shared/src/fast_shared/**",
            "packages/fast-shared/pyproject.toml",
            f"{here}/*.py",
            f"{here}/disjoint_inputs/*",
        ):
            cmd.extend(("--bundle-include", pattern))
        for env in (
            "FAST_SILICON_CPU_ONLY=1",
            "PYTHONPATH=packages/fast-shared/src:scripts:.",
            "OMP_NUM_THREADS=4",
            "VECLIB_MAXIMUM_THREADS=4",
            "OPENBLAS_NUM_THREADS=4",
        ):
            cmd.extend(("-e", env))
        subprocess.run(
            cmd + ["--", ".venv/bin/python", "-u", str(here / (phase + ".py")), key, chip], check=True
        )
finally:
    native.unlink(missing_ok=True)
