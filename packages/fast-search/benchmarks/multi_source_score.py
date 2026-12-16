"""Evaluate short extracted claims or generated replies against frozen source spans."""

import json
from collections import defaultdict
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median


def judge(docs, gold, row):
    ids, reply = row["ids"], row["reply"]
    if (
        len(ids) != 3
        or len(set(ids)) != 3
        or any(
            not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(docs)
            for i in ids
        )
    ):
        raise ValueError("corrupt passage ranking")
    if len(gold) not in (1, 2):
        raise ValueError("expected one or two questions")
    expected = [part["source"] for part in gold]
    for part in gold:
        i, a, text = part["source"], part["offset"], part["answer"]
        if i is not None and (
            not 0 <= i < len(docs)
            or not text
            or a < 0
            or docs[i][a : a + len(text)] != text
        ):
            raise ValueError("corrupt reference")
    valid = bool(
        row["valid"]
        and isinstance(reply, dict)
        and set(reply) == {"answer", "answer2", "source", "source2"}
    )
    pairs = (
        [(reply["answer" + s], reply["source" + s]) for s in ("", "2")] if valid else []
    )
    valid = valid and all(
        isinstance(ans, str)
        and isinstance(src, int)
        and not isinstance(src, bool)
        and 0 <= src <= 3
        for ans, src in pairs
    )
    if len(gold) == 1:
        valid = valid and pairs[-1] == ("", 0)
    available = None not in expected
    covered = available and set(expected).issubset(ids)
    claims = []
    for j, part in enumerate(gold):
        ans, src = pairs[j] if valid else (None, None)
        missing = part["source"] is None
        exact = valid and not missing and ans == part["answer"]
        cited = ids[src - 1] if src else None
        supported = exact and cited == part["source"]
        copied = bool(cited is not None and ans and ans in docs[cited])
        # A copied span must cover the annotated occurrence in the right
        # passage. Containment alone cannot establish semantic correctness.
        contains = False
        if copied and cited == part["source"]:
            start = part["offset"]
            end = start + len(part["answer"])
            # Limit possible matches to copies that include [start, end).
            contains = docs[cited].find(
                ans, max(0, end - len(ans)), start + len(ans)
            ) >= 0 and len(ans) >= len(part["answer"])
        claims.append(
            dict(
                exact=exact,
                supported=supported,
                correct_source=valid and not missing and cited == part["source"],
                copied=copied,
                contains=contains,
                cited=cited,
                missing=missing,
                abstain=valid and (ans, src) == ("", 0),
            )
        )
    return dict(
        valid=valid,
        answerable=available,
        covered=covered,
        exact=all(c["exact"] for c in claims),
        supported=available and all(c["supported"] for c in claims),
        contains=available and all(c["contains"] for c in claims),
        correct_abstention=all(c["missing"] and c["abstain"] for c in claims),
        abstained=all(c["abstain"] for c in claims),
        claims=claims,
    )


def coverage(name, reference, ids, spans=None):
    """Use entire reference spans for legal evidence, positive document IDs otherwise."""
    if name == "LegalBench":
        found = []
        for doc, a, b in reference:
            n = sum(
                max(0, min(b, y) - max(a, x))
                for i in ids
                for d, x, y in [spans[i]]
                if doc == d
            )
            found.append(n == b - a)
        return dict(covered=all(found), hits=sum(found), required=len(found))
    if name in ("unseen", "replay"):
        reference = [p["source"] for p in reference if p["source"] is not None]
    hits = len(set(reference).intersection(ids))
    return dict(
        covered=bool(reference) and hits == len(reference),
        hits=hits,
        required=len(reference),
    )


def evaluate(raw, gold, result, generate, *, legacy_driver=None):
    """Check the exact driver and workload. Old answer runs used 16-row prefixes."""
    legacy = legacy_driver is not None
    if legacy and not generate:
        raise ValueError("legacy prefixes apply only to archived generation runs")
    driver = (
        Path(legacy_driver) if legacy else Path(__file__).with_name("multi_source.py")
    )
    if (
        result["inputs"] != sha256(raw).hexdigest()
        or result["driver"] != sha256(driver.read_bytes()).hexdigest()
    ):
        raise ValueError("stale result")
    inputs = json.loads(raw)
    batches = iter(result["batches"])
    seen = {}
    cases = []
    timings = []
    arms = ("one", "lookup", "rerank", "split")
    for name, data in inputs.items():
        qa = name in ("replay", "unseen")
        if generate and not qa:
            continue
        refs = gold[name] if qa else list(gold[name]["refs"].values())
        if len(refs) != len(data["questions"]) or (
            qa and [[p["question"] for p in ref] for ref in refs] != data["questions"]
        ):
            raise ValueError("misaligned references")
        for width in (1, 2, 4, 8, 16):
            n = min(16, len(refs)) if legacy and width < 16 else len(refs)
            for rep, order in enumerate((arms, arms[::-1])):
                for arm in order:
                    batch_times = []
                    sizes = []
                    active = []
                    correct = abstentions = 0
                    for start in range(0, n, width):
                        batch = next(batches, None)
                        size = min(width, n - start)
                        key = dict(dataset=name, requested=width, rep=rep, arm=arm)
                        if (
                            batch is None
                            or any(batch[k] != v for k, v in key.items())
                            or batch["start"] != start
                            or len(batch["rows"]) != size
                            or batch["admitted"] != size
                        ):
                            raise ValueError("incomplete or reordered batches")
                        batch_times.append(batch["elapsed"])
                        sizes.append(size)
                        active.append(batch["active"])
                        for index, row in enumerate(batch["rows"], start):
                            ids = row["ids"]
                            if (
                                len(ids) != 3
                                or len(set(ids)) != 3
                                or any(not 0 <= i < len(data["docs"]) for i in ids)
                            ):
                                raise ValueError("invalid passage IDs")
                            if ids != seen.setdefault((name, arm, index), ids):
                                raise ValueError("unstable ranking")
                            ref = refs[index]
                            record = coverage(
                                name,
                                ref,
                                ids,
                                gold[name]["spans"] if name == "LegalBench" else None,
                            )
                            if generate:
                                record.update(judge(data["docs"], ref, row))
                                # Keep the generator's schema check and the stricter
                                # scoring decision without mutating the frozen reply.
                                row = row.copy()
                                row["raw_valid"] = row.pop("valid")
                                correct += record["supported"]
                                abstentions += record["correct_abstention"]
                            else:
                                correct += record["covered"]
                            cases.append(dict(**key, index=index, **row, **record))
                    seconds = sum(batch_times)
                    timings.append(
                        dict(
                            **key,
                            n=n,
                            admitted=sizes,
                            active=active,
                            seconds=seconds,
                            qps=n / seconds,
                            correct_per_s=correct / seconds,
                            correct_abstentions_per_s=abstentions / seconds
                            if generate
                            else None,
                            batch_ms_p50=1000 * median(batch_times),
                            batch_ms_p95=1000
                            * sorted(batch_times)[ceil(0.95 * len(batch_times)) - 1],
                        )
                    )
    if next(batches, None) is not None:
        raise ValueError("extra batch")
    return cases, timings


def summarize(cases):
    groups = defaultdict(list)
    for r in cases:
        name = r["dataset"]
        if name in ("unseen", "replay"):
            name += "." + ("absent", "single", "pair")[r["required"]]
        groups[name, r["requested"], r["rep"], r["arm"]].append(r)
    result = []
    for (name, width, rep, arm), rows in groups.items():
        fields = ["covered", "hits", "required"]
        if "claims" in rows[0]:
            fields.extend(
                [
                    "raw_valid",
                    "valid",
                    "exact",
                    "supported",
                    "contains",
                    "abstained",
                    "correct_abstention",
                ]
            )
        counts = {k: sum(r[k] for r in rows) for k in fields}
        claims = [c for r in rows for c in r.get("claims", []) if not c["missing"]]
        for k in ("exact", "correct_source", "supported", "copied", "contains"):
            if claims:
                counts["claim_" + k] = sum(c[k] for c in claims)
        result.append(
            dict(dataset=name, width=width, rep=rep, arm=arm, n=len(rows), **counts)
        )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument(
        "--legacy-driver",
        type=Path,
        help="Original generation driver using 16 questions below batch 16",
    )
    args = parser.parse_args()
    root = args.root
    for path in args.results:
        result = json.loads(path.read_text())
        cases, times = evaluate(
            (root / "inputs.json").read_bytes(),
            json.loads((root / "gold.json").read_text()),
            result,
            "model" in result,
            legacy_driver=args.legacy_driver,
        )
        for suffix, data in (
            ("cases", cases),
            ("times", times),
            ("summary", summarize(cases)),
        ):
            path.with_name(result["job"] + "-" + suffix + ".json").write_text(
                json.dumps(data, allow_nan=False)
            )
