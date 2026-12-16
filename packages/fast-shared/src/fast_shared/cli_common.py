"""Shared CLI parser builders and command runners for `embed`, `parquet`, and `serve`."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import importlib
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

from .embeddings import accepts_kwarg, truncate_and_normalize
from .parquet_pipeline import embed_parquet
from .server import EmbeddingHTTPServer


_EMB2_Q512_QR_VECTOR_SPACE = "emb2_q512_qr_v1"
_EMB2_Q512_DIM = 512


def _normalize_cli_vector_space(raw_vector_space: Any, *, req_dim: Any = None) -> str:
    """Normalize explicit CLI vector-space selector for `embed` (`None`/`'mrl'` -> `'mrl'`; fail closed)."""
    if raw_vector_space is None or raw_vector_space == "mrl":
        return "mrl"
    if isinstance(raw_vector_space, (bool, np.bool_)) or not isinstance(raw_vector_space, str):
        raise ValueError(
            f"Unsupported vector_space {raw_vector_space!r}; expected 'mrl', 'q512_qr', or {_EMB2_Q512_QR_VECTOR_SPACE!r}"
        )
    if raw_vector_space in ("q512_qr", _EMB2_Q512_QR_VECTOR_SPACE):
        if req_dim is not None and (
            isinstance(req_dim, (bool, np.bool_))
            or not isinstance(req_dim, (int, np.integer))
            or int(req_dim) != _EMB2_Q512_DIM
        ):
            raise ValueError(
                f"vector_space={raw_vector_space!r} requires --dimensions {_EMB2_Q512_DIM} (or omitted), "
                f"got {req_dim!r}"
            )
        return _EMB2_Q512_QR_VECTOR_SPACE
    raise ValueError(
        f"Unsupported vector_space {raw_vector_space!r}; expected 'mrl', 'q512_qr', or {_EMB2_Q512_QR_VECTOR_SPACE!r}"
    )


def add_embed_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
    allow_doc_prefix: bool = False,
    allow_dimensions: bool = False,
    allow_vector_space: bool | None = None,
) -> None:
    parser.add_argument("texts", nargs="*")
    parser.add_argument("--stdin", action="store_true")
    parser.add_argument("--query", action="store_true")
    parser.add_argument("--query-prefix", action="store_true")
    parser.add_argument(
        "--header-col",
        default=None,
        help="Optional input Parquet column containing per-document header/title text prepended to each row or chunk",
    )
    parser.add_argument(
        "--header-text",
        default=None,
        help="Optional static document header/title text prepended to each row or chunk",
    )
    if allow_doc_prefix:
        parser.add_argument("--document-prefix", action="store_true")
        parser.add_argument("--prefix", default=None)
        parser.add_argument("--prompt-name", default=None)
    if allow_dimensions:
        parser.add_argument(
            "--dimensions",
            type=int,
            default=None,
            help="Matryoshka output embedding dimensions (e.g. 128, 256, 512, 768)",
        )
    if allow_dimensions if allow_vector_space is None else bool(allow_vector_space):
        parser.add_argument(
            "--vector-space",
            choices=("mrl", "q512_qr", _EMB2_Q512_QR_VECTOR_SPACE),
            default="mrl",
            help="Output vector space (default: mrl; pass q512_qr / emb2_q512_qr_v1 for canonical 512D QR subspace)",
        )
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--json", action="store_true")


def add_parquet_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
    default_max_body_tokens: int | None = None,
    allow_doc_prefix: bool = False,
    allow_dimensions: bool = False,
    allow_vector_space: bool | None = None,
) -> None:
    parser.add_argument("--input", required=True, help="Parquet file, directory of .parquet files, or glob")
    parser.add_argument("--output", required=True, help="Output .parquet file or shard directory")
    parser.add_argument("--text-col", default=None)
    parser.add_argument("--keep-cols", nargs="+", default=None)
    parser.add_argument("--drop-text-col", action="store_true")
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    if allow_dimensions:
        parser.add_argument(
            "--dimensions",
            type=int,
            default=None,
            help="Matryoshka output embedding dimensions (e.g. 128, 256, 512, 768)",
        )
    if allow_dimensions if allow_vector_space is None else bool(allow_vector_space):
        parser.add_argument(
            "--vector-space",
            choices=("mrl", "q512_qr", _EMB2_Q512_QR_VECTOR_SPACE),
            default="mrl",
            help="Output vector space (default: mrl; pass q512_qr / emb2_q512_qr_v1 for canonical 512D QR subspace)",
        )
    parser.add_argument("--batch-rows", type=int, default=4096, help="Source rows per preparation batch; use a smaller value for long documents")
    parser.add_argument("--encode-batch-rows", type=int, default=4096, help="Maximum chunks per model call, after chunk expansion")
    parser.add_argument("--shard-rows", type=int, default=65536, help="Output rows per stored shard")
    parser.add_argument("--filter-ocr", action="store_true", help="Filter is_ocr==True or len(ocr_pages)>0")
    parser.add_argument("--ocr-pages-only", action="store_true", help="Slice body_text UTF-8 page_offsets to ocr_pages")
    parser.add_argument("--per-ocr-page", action="store_true", help="Emit 1 row (or chunk) per OCR page")
    parser.add_argument("--chunk", action="store_true", help="Split documents into overlapping token windows")
    parser.add_argument("--max-chunk-tokens", type=int, default=512, help="Maximum encoded chunk length, including prompt and special tokens (default: 512)")
    parser.add_argument("--max-body-tokens", type=int, default=default_max_body_tokens, help="Optional extra limit on original body tokens per chunk")
    parser.add_argument("--overlap", "--chunk-overlap", type=int, default=51, help="Overlap in original body tokens; must be smaller than the usable body window")
    parser.add_argument("--max-length", type=int, default=None, help="Token limit for unchunked input; --max-chunk-tokens controls chunked input")
    parser.add_argument("--skip-empty", action="store_true")
    parser.add_argument("--include-chunk-text", action="store_true")
    parser.add_argument("--query-prefix", action="store_true")
    parser.add_argument(
        "--header-col",
        default=None,
        help="Optional input Parquet column containing per-document header/title text prepended to each row or chunk",
    )
    parser.add_argument(
        "--header-text",
        default=None,
        help="Optional static document header/title text prepended to each row or chunk",
    )
    if allow_doc_prefix:
        parser.add_argument("--document-prefix", action="store_true")
        parser.add_argument("--prefix", default=None)
        parser.add_argument("--prompt-name", default=None)
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=1)


def add_serve_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
    allow_dimensions: bool = False,
) -> None:
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    if allow_dimensions:
        parser.add_argument(
            "--dimensions",
            type=int,
            default=None,
            help="Default Matryoshka output embedding dimensions (e.g. 128, 256, 512, 768)",
        )
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument(
        "--idle-unload-sec",
        type=float,
        default=0.0,
        help=(
            "Auto-evict model weights into a killable subprocess after N idle seconds "
            "(0 disables; >0 enables subprocess isolation and /v1/lifecycle/evict)."
        ),
    )


def run_embed_command(args: argparse.Namespace, make_engine: Callable[[argparse.Namespace], Any]) -> int:
    texts = list(args.texts)
    if args.stdin:
        texts.extend(line.rstrip("\r\n") for line in sys.stdin if line.rstrip("\r\n"))
    if not texts:
        print("No input text provided. Pass text arguments or --stdin.", file=sys.stderr)
        return 2

    eng = make_engine(args)
    kw: dict[str, Any] = {
        "is_query": args.query,
        "add_query_prefix": args.query_prefix,
        "mode": args.mode,
    }
    if hasattr(args, "document_prefix") and args.document_prefix:
        kw["add_document_prefix"] = True
    if getattr(args, "prefix", None) is not None:
        kw["prefix"] = args.prefix
    if getattr(args, "prompt_name", None) is not None:
        kw["prompt_name"] = args.prompt_name
    req_dim = getattr(args, "dimensions", None)
    eff_vs = _normalize_cli_vector_space(getattr(args, "vector_space", None), req_dim=req_dim)
    if (req_dim is not None or eff_vs != "mrl") and accepts_kwarg(eng.encode_texts, "dimensions"):
        kw["dimensions"] = _EMB2_Q512_DIM if (eff_vs != "mrl" and req_dim is None) else req_dim
    if accepts_kwarg(eng.encode_texts, "vector_space"):
        kw["vector_space"] = eff_vs
    elif eff_vs != "mrl":
        raise ValueError(
            f"Engine {type(eng).__name__!r}.encode_texts does not support vector_space={eff_vs!r}"
        )

    t0 = time.perf_counter()
    vecs = eng.encode_texts(texts, **kw)
    dt_ms = (time.perf_counter() - t0) * 1e3
    if vecs.ndim == 1:
        vecs = vecs[None, :]
    if eff_vs != "mrl":
        if int(vecs.shape[1]) != _EMB2_Q512_DIM:
            raise ValueError(
                f"Expected {_EMB2_Q512_DIM}D embeddings for vector_space={eff_vs!r}, "
                f"got shape {vecs.shape} (MRL prefix truncation is disallowed)"
            )
    elif req_dim is not None:
        vecs = truncate_and_normalize(vecs, req_dim)

    if args.json:
        print(
            json.dumps(
                {
                    "count": int(vecs.shape[0]),
                    "dim": int(vecs.shape[1]),
                    "vector_space": eff_vs,
                    "mode": args.mode,
                    "latency_ms": round(dt_ms, 3),
                    "embeddings": vecs.tolist(),
                }
            )
        )
    else:
        for i, row in enumerate(vecs):
            print(f"[{i}] norm={np.linalg.norm(row):.6f} vec[:6]={np.round(row[:6], 5).tolist()}")
        print(f"Encoded {vecs.shape[0]} text(s) in {dt_ms:.2f} ms (mode={args.mode}, vector_space={eff_vs})")
    return 0


def run_parquet_command(args: argparse.Namespace, make_engine: Callable[[argparse.Namespace], Any]) -> int:
    eng = make_engine(args)
    summary = embed_parquet(
        eng,
        args.input,
        args.output,
        text_col=args.text_col,
        keep_cols=args.keep_cols,
        drop_text_col=args.drop_text_col,
        mode=args.mode,
        dtype=args.dtype,
        batch_rows=args.batch_rows,
        encode_batch_rows=args.encode_batch_rows,
        shard_rows=args.shard_rows,
        filter_ocr=args.filter_ocr,
        ocr_pages_only=args.ocr_pages_only,
        per_ocr_page=args.per_ocr_page,
        chunk=args.chunk,
        max_body_tokens=args.max_body_tokens,
        overlap=args.overlap,
        max_length=args.max_length,
        max_chunk_tokens=args.max_chunk_tokens,
        skip_empty=args.skip_empty,
        include_chunk_text=args.include_chunk_text,
        prefix=getattr(args, "prefix", None),
        prompt_name=getattr(args, "prompt_name", None),
        add_query_prefix=args.query_prefix,
        add_document_prefix=bool(getattr(args, "document_prefix", False)),
        header_col=getattr(args, "header_col", None),
        header_text=getattr(args, "header_text", None),
        dimensions=getattr(args, "dimensions", None),
        vector_space=getattr(args, "vector_space", None),
        compression=args.compression,
        resume=args.resume,
        limit=args.limit,
        progress_every=args.progress_every,
    )
    print(
        f"DONE: files={summary.input_files} rows_read={summary.rows_read:,} "
        f"rows_emitted={summary.rows_emitted:,} tokens={summary.total_tokens:,} "
        f"elapsed={summary.elapsed_seconds:.2f}s throughput={summary.tokens_per_sec:,.0f} tok/s "
        f"({summary.rows_per_sec:,.0f} rows/s) -> {summary.output_path}"
    )
    return 0


def _serialize_cli_args_for_worker(args: argparse.Namespace) -> dict[str, Any]:
    """Extract JSON-serializable CLI Namespace fields for subprocess worker reconstruction."""
    out: dict[str, Any] = {}
    for key, val in vars(args).items():
        if key == "func" or callable(val):
            continue
        if isinstance(val, Path):
            out[key] = str(val)
        elif val is None or isinstance(val, (bool, int, float, str)):
            out[key] = val
        elif isinstance(val, (list, tuple)):
            items: list[Any] = []
            ok = True
            for x in val:
                if isinstance(x, Path):
                    items.append(str(x))
                elif x is None or isinstance(x, (bool, int, float, str)):
                    items.append(x)
                else:
                    ok = False
                    break
            if ok:
                out[key] = items
    return out


def _build_engine_from_cli_args(
    *,
    factory_module: str,
    factory_qualname: str,
    args_dict: Mapping[str, Any],
) -> Any:
    """Subprocess worker factory reconstructing ``argparse.Namespace`` and calling ``make_engine``."""
    mod = importlib.import_module(str(factory_module))
    fn: Any = mod
    for attr in str(factory_qualname).split("."):
        fn = getattr(fn, attr)
    return fn(argparse.Namespace(**dict(args_dict)))


def run_serve_command(
    args: argparse.Namespace,
    make_engine: Callable[[argparse.Namespace], Any],
    *,
    label: str,
) -> int:
    idle_unload_raw = getattr(args, "idle_unload_sec", 0.0)
    idle_unload_sec = float(idle_unload_raw) if idle_unload_raw is not None else 0.0
    if not math.isfinite(idle_unload_sec) or idle_unload_sec < 0.0:
        raise ValueError(f"--idle-unload-sec must be finite and >= 0, got {idle_unload_raw!r}")

    mode = getattr(args, "mode", None)
    if idle_unload_sec > 0.0:
        from .idle_evict import SubprocessIdleEngineManager

        mod_name = getattr(make_engine, "__module__", None)
        if mod_name == "__main__":
            main_mod = sys.modules.get("__main__")
            main_spec = getattr(main_mod, "__spec__", None) if main_mod is not None else None
            spec_name = getattr(main_spec, "name", None) if main_spec is not None else None
            if isinstance(spec_name, str) and spec_name and spec_name != "__main__":
                mod_name = spec_name
        qual_name = getattr(make_engine, "__qualname__", None)
        if not mod_name or mod_name == "__main__" or not qual_name or "<locals>" in qual_name:
            raise ValueError(
                f"--idle-unload-sec requires a top-level importable make_engine callable, got {make_engine!r}"
            )
        eng: Any = SubprocessIdleEngineManager(
            "fast_shared.cli_common:_build_engine_from_cli_args",
            factory_kwargs={
                "factory_module": mod_name,
                "factory_qualname": qual_name,
                "args_dict": _serialize_cli_args_for_worker(args),
            },
            idle_unload_sec=idle_unload_sec,
            model_name=label,
            preload=(not bool(getattr(args, "no_warmup", False))),
            use_rolling_in_worker=False,
        )
    else:
        eng = make_engine(args)

    srv = EmbeddingHTTPServer(eng, host=args.host, port=args.port, mode=mode)
    idle_note = f", idle_unload_sec={idle_unload_sec:g}" if idle_unload_sec > 0.0 else ""
    print(
        f"Serving {label} on http://{srv.host}:{srv.port} "
        f"(dim={getattr(eng, 'dim', '?')}, ane={eng.ane_available}, mode={mode or eng.default_mode}{idle_note})",
        flush=True,
    )
    prev_sigterm: Any = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        installed_sigterm = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if installed_sigterm:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        srv.close()
        close_fn = getattr(eng, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
    return 0


def add_index_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
    allow_dimensions: bool = False,
    allow_vector_space: bool = False,
) -> None:
    parser.add_argument("--input", required=True, help="Corpus file (.jsonl, .json, .txt, or .parquet)")
    parser.add_argument("--output", required=True, help="Path for the NumPy index")
    parser.add_argument("--format", choices=("numpy",), default="numpy", help="Index file format")
    parser.add_argument("--text-col", default=None, help="Text field/column name")
    parser.add_argument("--id-col", default=None, help="Document ID field/column name")
    parser.add_argument("--title-col", default=None, help="Document title field/column name")
    parser.add_argument("--sub-chunk-chars", type=int, default=None, help="Optional sub-chunk char length for MaxSim multi-vector indexing")
    parser.add_argument("--save-docs-sidecar", action="store_true", default=True, help="Save <output>.docs.json for hybrid BM25 + dense search")
    parser.add_argument("--no-docs-sidecar", action="store_false", dest="save_docs_sidecar")
    parser.add_argument("--no-metal", action="store_true", help="Force pure-CPU index encoding (Linux / zero-MLX safe)")
    if allow_dimensions:
        parser.add_argument("--dimensions", type=int, default=None, help="Target embedding dimensions")
    if allow_vector_space:
        parser.add_argument(
            "--vector-space",
            choices=("auto", "mrl", "q512_qr", "emb2_q512_qr_v1"),
            default="auto",
            help="Vector space selector (default: auto -> lossless emb2_q512_qr_v1 at 512d)",
        )
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--json", action="store_true")


def add_search_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
) -> None:
    parser.add_argument("queries", nargs="*", help="Query strings to search")
    parser.add_argument("--stdin", action="store_true", help="Read queries one per line from stdin")
    parser.add_argument("--index", required=True, help="Path to the NumPy index")
    parser.add_argument("--docs-sidecar", default=None, help="Optional corpus docs JSON for hybrid BM25/rerank modes")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results per query (default: 10)")
    parser.add_argument(
        "--retrieval-mode",
        choices=("dense", "bm25", "hybrid", "dense_rerank", "hybrid_rerank", "maxsim"),
        default="dense",
        help="Search mode (default: dense; use hybrid for BM25 + Dense fusion, maxsim for multi-vector)",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=("tmm_cc", "rrf"),
        default="tmm_cc",
        help="Hybrid fusion algorithm (default: tmm_cc; or rrf)",
    )
    parser.add_argument(
        "--reranker",
        choices=("none", "genrm", "genrm_choice"),
        default="none",
        help="Optional Stage-2 neural reranker for dense_rerank/hybrid_rerank (default: none)",
    )
    parser.add_argument(
        "--rerank-margin-threshold",
        type=float,
        default=None,
        help="Optional Pareto margin+consensus rerank bypass threshold",
    )
    parser.add_argument("--no-metal", action="store_true", help="Force pure-CPU search")
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--json", action="store_true")


def run_index_command(args: argparse.Namespace, make_engine: Callable[[argparse.Namespace], Any]) -> int:
    from fast_search.commands import run_index_command as build

    return build(args, make_engine)


def run_search_command(args: argparse.Namespace, make_engine: Callable[[argparse.Namespace], Any], *, reranker: Any | None = None) -> int:
    from fast_search.commands import run_search_command as search

    return search(args, make_engine, reranker=reranker)
