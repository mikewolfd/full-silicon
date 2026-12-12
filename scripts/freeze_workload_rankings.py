"""Build a frozen page ranking with a pinned BGE encoder and the local RAG profile.

Run from the repository root under fast-worker (gpu), with local BGE weights.
The pinned source object must exist in the local Git repository.
This produces ranked page IDs only. Model generation runs in a separate process.
"""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

REVISION = "ed0ec92e1de6960fc268d876396e0d01da6a2e64"
SOURCE_DIRS = ["packages/fast-shared/src", "packages/fast-bge-small/src"]


def rank(path):
    from fast_bge_small import BGE_QUERY_PREFIX, FastBgeSmall
    from fast_shared.vpack_profiles import vpack_profile

    raw = Path(path).read_bytes()
    fixture = json.loads(raw)
    profile = vpack_profile("local_rag")
    rankings = {}
    with closing(
        FastBgeSmall(
            default_mode="gpu", enable_ane=False, warmup=False, local_files_only=True
        )
    ) as encoder:
        files = (encoder.paths.weights_npz, encoder.paths.tokenizer_json)
        identity = [sha256(p.read_bytes()).hexdigest() for p in files]
        for case in fixture["cases"]:
            pages = fixture["documents"][case["document"]]["pages"]
            ids = case["order"]
            vectors = encoder.encode_texts([f"{i} {pages[i]}" for i in ids], mode="gpu")
            query = encoder.encode_texts(
                [case["query"]], is_query=True, add_query_prefix=True, mode="gpu"
            )
            index = profile.build(vectors)
            result, _ = profile.search(index, query, k=len(ids))
            ranked = [int(i) for i in result[0]]
            if sorted(ranked) != list(range(len(ids))):
                raise ValueError(f"unexpected search results for {case['case']}")
            rankings[case["case"]] = [ids[i] for i in ranked]
    return {
        "fixture_sha256": sha256(raw).hexdigest(),
        "profile": "local_rag",
        "codec": profile.codec,
        "depth": profile.depth,
        "precision": profile.precision,
        "encoder": "fast-bge-small",
        "prefix": BGE_QUERY_PREFIX,
        "weights_sha256": identity[0],
        "tokenizer_sha256": identity[1],
        "source_revision": REVISION,
        "filter": None,
        "index": "one per case, all pages in case order",
        "rankings": rankings,
    }


if __name__ == "__main__":
    # Use exactly the reviewed version even in a checkout without this profile.
    with TemporaryDirectory() as work:
        archive = Path(work) / "source.tar"
        with archive.open("wb") as stream:
            subprocess.run(
                ["git", "archive", REVISION, *SOURCE_DIRS], stdout=stream, check=True
            )
        with tarfile.open(archive) as snapshot:
            snapshot.extractall(work, filter="data")
        sys.path[:0] = [str(Path(work) / src) for src in SOURCE_DIRS]
        print(json.dumps(rank(sys.argv[1]), sort_keys=True, indent=2))
