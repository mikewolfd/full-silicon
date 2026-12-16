"""Inspect CPU support or use dense NumPy embeddings from the command line."""

import argparse
import json

import numpy as np

from .backends.isa import detect_cpu_isa
from .index import CompactRetrievalIndex


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fast-search")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("isa", help="Inspect available CPU features")
    build = commands.add_parser("index", help="Index a 2D array of document embeddings")
    build.add_argument("vectors", help="NumPy .npy file")
    build.add_argument("output", help="New directory")
    inspect = commands.add_parser("inspect", help="Inspect an index directory")
    inspect.add_argument("path")
    search = commands.add_parser("search", help="Search by query embeddings")
    search.add_argument("path")
    search.add_argument("queries", help="NumPy .npy file")
    search.add_argument("-k", "--top-k", type=int, default=10)
    args = parser.parse_args(argv)
    if args.command == "isa":
        print(json.dumps(detect_cpu_isa()))
        return 0
    if args.command == "index":
        idx = CompactRetrievalIndex(np.load(args.vectors, allow_pickle=False))
        idx.save_mmap(args.output)
    else:
        idx = CompactRetrievalIndex.load_mmap(args.path)
    try:
        if args.command == "search":
            q = np.atleast_2d(np.load(args.queries, allow_pickle=False))
            docs, scores = idx.search(q, k=args.top_k)
            print(
                json.dumps(
                    [
                        [
                            {"index": int(i), "score": float(s)}
                            for i, s in zip(row, values)
                            if i >= 0
                        ]
                        for row, values in zip(docs, scores)
                    ]
                )
            )
        else:
            print(
                json.dumps(
                    dict(
                        num_docs=idx.num_docs,
                        dim=idx.dim,
                        mode=idx.mode,
                        vector_space=idx.vector_space,
                    )
                )
            )
    finally:
        idx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
