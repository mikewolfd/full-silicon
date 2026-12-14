"""Measure headroom endpoints on genuine, disjoint passage and query embeddings."""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from screen import run_fixture


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("queries", type=Path)
    p.add_argument("rows", type=int)
    p.add_argument("label")
    p.add_argument("out", type=Path)
    p.add_argument("--peer", default="pq4d", choices=["pq4d", "binary_int8"])
    a = p.parse_args()
    docs = np.load(a.corpus, mmap_mode="r")[: a.rows]
    queries = np.load(a.queries, mmap_mode="r")[:128]
    assert len(docs) == a.rows
    with tempfile.TemporaryDirectory() as td:
        so = Path(td) / "scan.dylib"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-dynamiclib",
                str(Path(__file__).with_name("scan.cc")),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        lib.scan.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )
        lib.scan.restype = None
        result = run_fixture(docs, queries, a.label, lib, peer=a.peer)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
