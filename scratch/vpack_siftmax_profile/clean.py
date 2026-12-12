"""Remove only a completed stage.py run's verified temporary files from the two Macs."""

import hashlib
from pathlib import Path
import re
import subprocess as sp
import sys


def clean(folder, digest):
    root = Path(folder)
    assert re.fullmatch(r"/private/tmp/vpack-sift-[a-f0-9]{32}", folder)
    assert root.resolve() == root
    archive = root / "legal.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
    for part in root.glob("part[0-9][0-9].bin"):
        part.unlink()
    archive.unlink()
    root.rmdir()


if __name__ == "__main__":
    folder = sys.argv[1]
    if len(sys.argv) == 3:
        clean(folder, sys.argv[2])
    else:
        digest = hashlib.sha256((Path(folder) / "legal.npz").read_bytes()).hexdigest()
        path = Path(__file__).relative_to(Path.cwd())
        sp.run(
            [
                ".venv/bin/fast-worker",
                "run",
                "--profile",
                "cpu",
                "--pausable",
                "--cpu-cores",
                "1",
                "--cpu-threads",
                "1",
                "--require",
                "chip=M5",
                "--cwd",
                str(Path.cwd()),
                "--sync",
                "bundle",
                "--bundle-include",
                str(path),
                "--token-file",
                str(Path.home() / ".local/state/fast-worker/token"),
                "--",
                "/usr/bin/python3",
                str(path),
                folder,
                digest,
            ],
            check=True,
        )
        clean(folder, digest)
