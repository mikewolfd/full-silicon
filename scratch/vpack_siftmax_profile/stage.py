"""From repository root, run with PYTHONPATH=packages/fast-shared/src and archive as argv[1]."""

from pathlib import Path
import hashlib
import subprocess as sp
import sys
import tempfile
import uuid
import numpy as np
from fast_shared.outcome_eval import load_longembed_subset, load_nanobeir_subset


def labels(data):
    cols = {d: i for i, d in enumerate(sorted(data["corpus"]))}
    return np.asarray(
        [
            [cols[d] if d in cols else -1, qi, v]
            for qi, q in enumerate(sorted(data["queries"]))
            for d, v in data["qrels"][q].items()
        ]
    )


with np.load(sys.argv[1], allow_pickle=False) as z:
    parts = {
        k: z[k]
        for k in z.files
        if k.startswith(("lb2_", "le2w_", "sf_"))
        and k.endswith(
            (
                "sub_vecs",
                "win_vecs",
                "qp_vecs",
                "qp_offsets",
                "doc_offsets",
                "chunk4k_offsets",
            )
        )
    }
parts["sf_labels"] = labels(load_nanobeir_subset("NanoSciFact", local_files_only=True))
parts["le2w_labels"] = labels(load_longembed_subset("2wikimqa", local_files_only=True))
remote = "/private/tmp/vpack-sift-" + uuid.uuid4().hex
folder = Path(remote)
folder.mkdir(mode=0o700)
archive = folder / "legal.npz"
np.savez(archive, **parts)
print(remote, flush=True)
worker = ".venv/bin/fast-worker"


def submit(label, cwd, pattern, program, *args):
    cmd = [
        worker,
        "submit",
        "--profile",
        "cpu",
        "--pausable",
        "--require",
        "chip=M5",
        "--cpu-cores",
        "1",
        "--cpu-threads",
        "1",
        "--mem-gb",
        "0.2",
        "--est-sec",
        "3",
        "--cwd",
        str(cwd),
        "--sync",
        "bundle",
        "--token-file",
        str(Path.home() / ".local/state/fast-worker/token"),
        "--bundle-include",
        pattern,
        "--label",
        label,
        "--timeout-sec",
        "45",
        "--",
        "/usr/bin/python3",
        "-c",
        program,
        *args,
    ]
    return sp.check_output(cmd, text=True).strip()


with tempfile.TemporaryDirectory(dir="/private/tmp") as td:
    td = Path(td)
    jobs = []
    with archive.open("rb") as f:
        for i, block in enumerate(iter(lambda: f.read(14 * 1024**2), b"")):
            p = td / f"part{i:02}.bin"
            p.write_bytes(block)
            jobs.append(
                submit(
                    "sift-stage",
                    td,
                    p.name,
                    "from pathlib import Path; import shutil,sys; out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True,mode=0o700); shutil.copyfile(sys.argv[2],out/sys.argv[2])",
                    remote,
                    p.name,
                )
            )
    print(jobs, flush=True)
    sp.run([worker, "wait", *jobs, "--timeout-sec", "300"], check=True)
    p = td / "receipt.txt"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    p.write_text(digest)
    join = submit(
        "sift-verify",
        td,
        p.name,
        'from pathlib import Path; import hashlib,sys; root=Path(sys.argv[1]); data=b"".join(p.read_bytes() for p in sorted(root.glob("part*.bin"))); assert hashlib.sha256(data).hexdigest()==Path("receipt.txt").read_text(); (root/"legal.npz").write_bytes(data)',
        remote,
    )
    sp.run([worker, "wait", join, "--timeout-sec", "300"], check=True)
