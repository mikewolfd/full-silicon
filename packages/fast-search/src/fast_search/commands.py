"""Index and search commands shared by the public embedding engines."""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
import numpy as np

from ._math import accepts_kwarg
from .hybrid import BM25Index, GenRMRerankFusion, HybridRetrievalPipeline
from .index import CompactRetrievalIndex


def _load_corpus_input(
    input_path: str,
    *,
    text_col: str | None = None,
    id_col: str | None = None,
    title_col: str | None = None,
) -> tuple[list[str], list[str], list[str | None] | None]:
    """Load documents from `.jsonl`, `.json`, `.txt`, or `.parquet` for CLI index building."""
    from pathlib import Path

    p = Path(input_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Corpus file not found: {p}")

    texts: list[str] = []
    doc_ids: list[str] = []
    titles: list[str | None] = []
    has_title = False
    suffix = p.suffix.lower()

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(p)
        cols = set(tbl.column_names)
        t_col = text_col or next(
            (c for c in ("text", "body_text", "content", "document") if c in cols), None
        )
        if t_col is None:
            raise ValueError(
                f"Could not find text column in {p} (columns={sorted(cols)}); pass --text-col"
            )
        raw_texts = tbl[t_col].to_pylist()
        raw_ids = tbl[id_col].to_pylist() if (id_col and id_col in cols) else None
        raw_titles = (
            tbl[title_col].to_pylist() if (title_col and title_col in cols) else None
        )
        has_title = raw_titles is not None
        for i, txt in enumerate(raw_texts):
            texts.append("" if txt is None else str(txt))
            doc_ids.append(
                str(raw_ids[i])
                if (raw_ids is not None and raw_ids[i] is not None)
                else f"doc-{i}"
            )
            titles.append(
                None
                if (raw_titles is None or raw_titles[i] is None)
                else str(raw_titles[i])
            )
    elif suffix in (".jsonl", ".ndjson", ".json"):
        raw = p.read_text(encoding="utf-8")
        if suffix == ".json":
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise ValueError(
                    f"JSON corpus {p} must be a list of strings or objects"
                )
        else:
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        for i, row in enumerate(rows):
            if isinstance(row, str):
                texts.append(row)
                doc_ids.append(f"doc-{i}")
                titles.append(None)
            elif isinstance(row, dict):
                t_key = text_col or next(
                    (
                        k
                        for k in ("text", "body_text", "content", "document")
                        if k in row
                    ),
                    None,
                )
                if t_key is None:
                    raise ValueError(
                        f"Row {i} in {p} missing text field; pass --text-col"
                    )
                texts.append("" if row[t_key] is None else str(row[t_key]))
                id_key = id_col or next(
                    (k for k in ("id", "doc_id", "docId") if k in row), None
                )
                doc_ids.append(
                    str(row[id_key])
                    if (id_key and row.get(id_key) is not None)
                    else f"doc-{i}"
                )
                ttl_key = title_col or ("title" if "title" in row else None)
                if ttl_key and row.get(ttl_key) is not None:
                    has_title = True
                    titles.append(str(row[ttl_key]))
                else:
                    titles.append(None)
            else:
                raise ValueError(f"Unsupported row type {type(row).__name__} in {p}")
    else:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            s = line.strip()
            if s:
                texts.append(s)
                doc_ids.append(f"doc-{i}")
                titles.append(None)
    return texts, doc_ids, (titles if has_title else None)


def _engine(stack, make_engine, args):
    eng = make_engine(args)
    if callable(getattr(eng, "close", None)):
        stack.callback(eng.close)
    return eng


def run_index_command(args, make_engine) -> int:
    if getattr(args, "format", "numpy") != "numpy":
        raise ValueError("Build a NumPy index directory.")
    root = Path(args.output).expanduser()
    if root.exists() or root.is_symlink():
        raise FileExistsError("Choose a new directory for this index.")
    texts, ids, titles = _load_corpus_input(
        args.input, text_col=args.text_col, id_col=args.id_col, title_col=args.title_col
    )
    t0 = time.perf_counter()
    with ExitStack() as stack:
        eng = _engine(stack, make_engine, args)
        kwargs = dict(doc_ids=ids, encode_mode=args.mode)
        for key, value in (
            ("mrl_dim", getattr(args, "dimensions", None)),
            ("vector_space", getattr(args, "vector_space", None)),
            ("sub_chunk_chars", getattr(args, "sub_chunk_chars", None)),
            ("titles", titles),
            ("doc_titles", titles),
        ):
            if value is not None and accepts_kwarg(eng.build_index, key):
                kwargs[key] = value
        index = eng.build_index(texts, **kwargs)
        if index.num_docs != len(ids):
            raise ValueError("Document count differs from the encoded corpus.")
        index.save_mmap(root)
        (root / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
        meta = dict(
            format="numpy",
            output=str(root),
            num_docs=len(ids),
            dim=index.dim,
            vector_space=index.vector_space,
        )
        if args.save_docs_sidecar:
            docs = root / "docs.json"
            docs.write_text(
                json.dumps(dict(doc_ids=ids, doc_texts=texts, doc_titles=titles)),
                encoding="utf-8",
            )
            meta["docs_sidecar"] = str(docs)
        meta["elapsed_s"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(meta) if args.json else f"Indexed {len(ids)} documents in {root}")
    return 0


def run_search_command(args, make_engine, *, reranker=None) -> int:
    queries = list(args.queries)
    if args.stdin:
        queries.extend(line.rstrip() for line in sys.stdin if line.strip())
    if not queries:
        print("Pass a query or --stdin.", file=sys.stderr)
        return 2
    root = Path(args.index).expanduser()
    t0 = time.perf_counter()
    results = []
    mode = args.retrieval_mode
    with ExitStack() as stack:
        idx = CompactRetrievalIndex.load_mmap(root)
        stack.callback(idx.close)
        if mode == "maxsim" and not idx.is_multi_vector:
            raise ValueError("MaxSim requires a multi-vector index.")
        meta = root / "ids.json"
        doc_ids = (
            json.loads(meta.read_text(encoding="utf-8"))
            if meta.exists()
            else list(map(str, range(idx.num_docs)))
        )
        if not isinstance(doc_ids, list) or len(doc_ids) != idx.num_docs:
            raise ValueError("Invalid document IDs")
        docs = None
        if mode not in ("dense", "maxsim"):
            path = (
                Path(args.docs_sidecar).expanduser()
                if args.docs_sidecar
                else root / "docs.json"
            )
            if not path.is_file():
                raise ValueError("This search mode requires a document sidecar.")
            docs = json.loads(path.read_text(encoding="utf-8"))
            if (
                docs.get("doc_ids", doc_ids) != doc_ids
                or len(docs["doc_texts"]) != idx.num_docs
            ):
                raise ValueError("Sidecar does not match this index.")
        vectors = None
        if mode != "bm25":
            eng = _engine(stack, make_engine, args)
            kw = dict(is_query=True, add_query_prefix=True, mode=args.mode)
            if accepts_kwarg(eng.encode_texts, "dimensions"):
                kw["dimensions"] = idx.dim
            if accepts_kwarg(eng.encode_texts, "vector_space"):
                kw["vector_space"] = idx.vector_space or "mrl"
            elif idx.vector_space:
                raise ValueError(
                    "This encoder does not support the index vector space."
                )
            vectors = np.atleast_2d(eng.encode_texts(queries, **kw))
        if docs is None:
            ids, scores = idx.search(
                vectors, k=args.top_k, query_vector_space=idx.vector_space
            )
            for text, row, values in zip(queries, ids, scores, strict=True):
                hits = [
                    dict(doc_id=doc_ids[i], doc_idx=int(i), score=float(v))
                    for i, v in zip(row, values)
                    if i >= 0
                ]
                results.append(dict(query=text, hits=hits))
        else:
            rm = "choice" if args.reranker == "genrm_choice" else "pointwise"
            if mode.endswith("_rerank") and reranker is None:
                if args.reranker == "none":
                    raise ValueError("Specify a reranker for this retrieval mode.")
                reranker = stack.enter_context(GenRMRerankFusion(genrm_mode=rm))
            pipe = stack.enter_context(
                HybridRetrievalPipeline(
                    dense_index=idx,
                    bm25_index=BM25Index(docs["doc_texts"]),
                    doc_texts=docs["doc_texts"],
                    doc_titles=docs.get("doc_titles"),
                    doc_ids=doc_ids,
                    query_vector_space=idx.vector_space,
                    reranker=reranker,
                    genrm_mode=rm,
                    rerank_margin_threshold=args.rerank_margin_threshold,
                    fusion_mode=args.fusion_mode,
                )
            )
            rows = pipe.search_detailed(queries, vectors, k=args.top_k, mode=mode)
            for text, row in zip(queries, rows, strict=True):
                results.append(dict(query=text, hits=[vars(hit) for hit in row]))
    if args.json:
        print(
            json.dumps(
                dict(latency_ms=(time.perf_counter() - t0) * 1000, results=results)
            )
        )
    else:
        for row in results:
            print(row["query"])
            for rank, hit in enumerate(row["hits"], 1):
                print(f"  {rank}. {hit['doc_id']} ({hit['score']:.4f})")
    return 0
