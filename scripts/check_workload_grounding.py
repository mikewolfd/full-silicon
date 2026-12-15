"""Compare evidence and generation settings on the versioned synthetic workload.

Run under fast-worker (gpu). This is a correctness check, never a timing benchmark.
Retain failures and abstentions. The model and the runtime validator never see the
reference output. Use independent, previously unseen documents before promotion.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

from fast_shared.workload_grounding import load_cases, score_case, validate_grounding
from fast_shared.workload_scenarios import scenario_settings

FIXTURE = (
    Path(__file__).resolve().parents[1] / "tests/fixtures/workloads/grounding.json"
)
# This binds the reviewed profile, encoder files, query prefix, index, filter and ranks.
RANKING_SHA256 = "a2a54f6d60bdcd7eafe30ae18b57fa4f0a7b221dc934b0b86b8018957c39ec72"
SETTINGS = {
    "native": (),
    "gpu": ("--mode=gpu",),
    "cache-off": ("--no-kv-i8",),
    "compact": ("--compact-json",),
    "flexible": ("--whitespace-flexible",),
    "draft-off": ("--no-speculative",),
}
OBSERVATIONS = {
    "gpu": ("mode_used", "gpu"),
    "cache-off": ("slot_kv_i8", False),
    "compact": ("json_layout", "compact"),
    "flexible": ("json_layout", "flexible"),
    "draft-off": ("speculative", False),
}


def fingerprint(data, *, ordered=False):
    return sha256(
        json.dumps(
            data, sort_keys=not ordered, ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def load_rankings(path, cases, fixture_sha):
    """Reject stale or incomplete page rankings before starting a model."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != RANKING_SHA256:
        raise ValueError("Unreviewed ranking file or changed retrieval evidence")
    data = json.loads(raw)
    data["ranking_sha256"] = RANKING_SHA256
    if data["fixture_sha256"] != fixture_sha or data["profile"] != "local_rag":
        raise ValueError("Wrong retrieval fixture or profile")
    if (data["codec"], data["precision"], data["depth"]) != ("pq4d_c16", "fp16", 128):
        raise ValueError("Unexpected local_rag settings")
    ranks = data["rankings"]
    if set(ranks) != {case["case"] for case in cases}:
        raise ValueError("Retrieval case IDs differ from the manifest")
    for case in cases:
        ranked = ranks[case["case"]]
        if not isinstance(ranked, list) or sorted(ranked) != sorted(case["pages"]):
            raise ValueError(f"Expected a permutation of page IDs for {case['case']}")
    return data


def retrieve(case, route, rankings):
    """Return IDs in rank order. Only the request and the available pages guide selection."""
    pages = case["pages"]
    request = case["request"]
    if route == "full":
        return list(pages)
    if route == "scope":
        if "vendor" in request:
            return [p for p, text in pages.items() if request["vendor"] in text]
        targets = request["pages"] if "pages" in request else [request["page"]]
        return [p for p in pages if p in targets]
    if route == "dense":
        return rankings["rankings"][case["case"]]
    if route != "keyword":
        raise ValueError(f"Unknown retrieval route {route}")
    from fast_shared.hybrid_retrieval import BM25Index

    ids = list(pages)
    index = BM25Index(
        [f"{p} {pages[p]}" for p in ids], cpu_backend="numpy", max_threads=1
    )
    indices, scores = index.search(case["query"], k=len(ids), positive_only=True)
    return [
        ids[i] for i, score in zip(indices, scores, strict=True) if i >= 0 and score > 0
    ]


def schedule(cases, dense):
    routes = ["keyword"] + (["dense"] if dense else [])
    sources = [
        ("full", None),
        ("scope", None),
        *((route, k) for route in routes for k in (1, 3)),
    ]
    for variant in SETTINGS:
        for case in cases:
            for route, k in sources if variant == "native" else sources[:1]:
                yield {"case": case["case"], "setting": variant, "route": route, "k": k}


def measure(engine, args, case, spec, rankings):
    """Keep raw generation, checked output and direct computation separate."""
    requested = scenario_settings(args)["requested"]
    row = {
        **spec,
        "split": case["split"],
        "document": case["document"],
        "scenario": case["scenario"],
        "requested": requested,
        "passed": False,
    }
    try:
        ids = retrieve(case, spec["route"], rankings)
    except Exception as exc:
        return {
            **row,
            "error": type(exc).__name__,
            "search": "failed",
            "validation": score_case(case, {}, None, search_failed=True),
        }
    # Restore page order after ranking. Merely reordering the same source would
    # otherwise confound the effect of supplying fewer passages.
    chosen = set(ids[: spec["k"]])
    shown = {p: t for p, t in case["pages"].items() if p in chosen}
    prompt = (
        case["question"] + "\n\n" + "\n".join(f"[{p}] {t}" for p, t in shown.items())
    )
    required = set(case["spans"])
    row.update(
        search="ok" if ids else "empty",
        retrieved=ids,
        shown=list(shown),
        missing_retrieved=sorted(required.difference(ids)),
        missing_shown=sorted(required - chosen),
        input_sha256=fingerprint(
            [prompt, case["schema"], args.temperature, args.max_tokens], ordered=True
        ),
    )
    try:
        item = engine.generate(
            prompt,
            json_schema=case["schema"],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            mode=args.mode,
            speculative=requested["speculative"],
            speculative_mode=args.speculative_mode,
            whitespace_flexible=args.whitespace_flexible,
        )
    except Exception as exc:
        return {**row, "error": type(exc).__name__, "generation": "failed"}
    finished = item.finish_reason == "stop" and bool(item.valid_schema)
    validation = score_case(case, shown, item.parsed)
    if not finished:
        validation.update(passed=False, safe=None, status="incomplete")
    row.update(
        raw=item.text,
        parsed=item.parsed,
        observed=item.generation_settings,
        prompt_tokens=item.prompt_tokens,
        completion_tokens=item.completion_tokens,
        valid_schema=bool(item.valid_schema),
        finish=item.finish_reason,
        validation=validation,
        passed=validation["passed"],
    )
    return row


def check_controls(cases):
    for case in cases:
        for key, want in (("expected", True), ("bad", False)):
            result = validate_grounding(case["request"], case["pages"], case[key])
            if (
                result["passed"] is not want
                or (fingerprint(result["safe"]) == fingerprint(case[key])) != want
            ):
                raise ValueError(f"Runtime failed its control for {case['case']}/{key}")
            if score_case(case, case["pages"], case[key])["passed"] is not want:
                raise ValueError(
                    f"Scorer rejected its control for {case['case']}/{key}"
                )


def transition(before, after):
    if before:
        return "kept" if after else "lost"
    return "gained" if after else "both_failed"


def observed_change(ref, row):
    key, target = OBSERVATIONS[row["setting"]]
    before, after = ((arm.get("observed") or {}).get(key) for arm in (ref, row))
    if type(before) is not type(target) or type(after) is not type(target):
        return "missing_observations"
    if after != target:
        return "request_not_applied"
    return "same_observations" if before == after else "change_observed"


def reports(expected, rows):
    """Summarize case transitions without allowing gains to hide lost passing cases."""
    if not expected or len(rows) != len(expected):
        raise ValueError("Incomplete workload schedule")
    by_key = {}
    for spec, row in zip(expected, rows, strict=True):
        key = tuple(spec[k] for k in ("case", "setting", "route", "k"))
        if key in by_key or any(row[k] != v for k, v in spec.items()):
            raise ValueError("Duplicate, reordered or mismatched observation")
        by_key[key] = row
    groups = defaultdict(lambda: defaultdict(list))
    support, fields = [], []
    for row in rows:
        case = row["case"]
        if row["setting"] == "native":
            keys = (
                "case",
                "split",
                "route",
                "k",
                "search",
                "retrieved",
                "shown",
                "missing_retrieved",
                "missing_shown",
                "parsed",
                "validation",
                "passed",
                "error",
            )
            target = fields if row["scenario"] == "structured-extraction" else support
            target.append({k: row[k] for k in keys if k in row})
            continue
        ref = by_key[case, "native", "full", None]
        group = groups[row["setting"]]
        if "error" in row or "error" in ref:
            group["unverified"].append(case)
            continue
        for key in ("input_sha256", "checkpoint", "split", "document", "scenario"):
            if not ref.get(key) or row.get(key) != ref[key]:
                raise ValueError(f"Missing or changed {key} for {case}")
        group[transition(ref["passed"], row["passed"])].append(case)
        if fingerprint(row["parsed"]) != fingerprint(ref["parsed"]):
            group["changed_values"].append(case)
        group[observed_change(ref, row)].append(case)
        if row["scenario"] == "structured-extraction":
            # A wrong total must not hide the loss of a previously correct ID.
            for field in ("id", "date", "po", "ship_to", "balance"):
                before, after = (
                    arm["validation"]["status"] != "incomplete"
                    and arm["validation"]["checks"][field]
                    for arm in (ref, row)
                )
                group["fields_" + transition(before, after)].append(f"{case}.{field}")
    return {"support": support, "fields": fields, "settings": dict(groups)}


def run(fixture, dense_path, split, emit):
    from fast_gemma4 import cli

    cases = load_cases(fixture)
    digest = sha256(fixture.read_bytes()).hexdigest()
    dense = load_rankings(dense_path, cases, digest) if dense_path else None
    chosen = {c["case"]: c for c in cases if split == "all" or c["split"] == split}
    check_controls(chosen.values())
    expected = list(schedule(chosen.values(), dense is not None))
    if not expected:
        raise ValueError("No cases for split")
    emit(
        {
            "manifest": {
                "fixture_sha256": digest,
                "expected": expected,
                "split": split,
                "retrieval": {k: v for k, v in dense.items() if k != "rankings"}
                if dense
                else None,
                "excluded": [] if dense else ["dense: no local_rag ranking file"],
                "settings": SETTINGS,
                "purpose": "functional",
                "batch_size": 1,
            }
        }
    )
    parser = cli.build_parser()
    rows = []
    model = None
    for variant, flags in SETTINGS.items():
        args = parser.parse_args(
            ["generate", "--no-warmup", "--temperature=0", "--max-tokens=100", *flags]
        )
        with closing(cli._make_engine(args)) as engine:
            checkpoint = Path(engine.model.model_dir).name
            if model is not None and checkpoint != model:
                raise ValueError("Checkpoint changed during paired run")
            model = checkpoint
            for spec in expected:
                if spec["setting"] == variant:
                    row = measure(engine, args, chosen[spec["case"]], spec, dense)
                    row["checkpoint"] = checkpoint
                    rows.append(row)
                    emit({"observation": row})
    emit({"reports": reports(expected, rows)})
    return int(any("error" in r for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument(
        "--dense-rankings",
        type=Path,
        help="Frozen local_rag ranks for this exact fixture",
    )
    parser.add_argument("--split", choices=("dev", "eval", "all"), default="dev")
    args = parser.parse_args()
    return run(
        args.fixture,
        args.dense_rankings,
        args.split,
        lambda record: print(
            json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
