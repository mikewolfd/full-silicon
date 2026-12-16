"""Incremental multi-source retrieval screen. Only unlabeled inputs enter this process."""

import argparse
import json
import os
import platform
import re
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from fast_search.hybrid import BM25Index, ENGLISH_STOPWORDS

ARMS = ("one", "lookup", "rerank", "split")
NAME = re.compile(r"\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*")
WIDTHS = (1, 2, 4, 8, 16)
QUESTION_PREFIX = re.compile(
    r"^(?:Are|Is|Was|Were|Do|Did|Does|Can|Which|Who|What|Has|Have|Had|Between|When|Where)\s+"
)


def subjects(text):
    # Keep question auxiliaries out of names such as "Were Scott Derrickson".
    if text.endswith("?"):
        text = QUESTION_PREFIX.sub("", text)
    return [
        s
        for m in NAME.finditer(text)
        if len(s := m.group().lower()) >= 3
        and s not in ENGLISH_STOPWORDS
        and s not in ("what", "when", "which", "where", "whose", "how", "who", "why")
    ]


def parts_of(questions):
    if len(questions) == 2:
        return questions
    q = QUESTION_PREFIX.sub("", questions[0])
    # A conjunction between verbs (e.g. "destroy or return") is not
    # evidence of two named subjects, even when both clauses contain names.
    parts = re.split(r"\s+(?:and|or|versus)\s+(?=(?:(?:the|a|an)\s+)?[A-Z0-9])", q)
    if (
        q.endswith("?")
        and len(parts) == 2
        and all(map(subjects, parts))
        and (
            re.search(
                r"\b(both|either|versus|same|earlier|later|older|younger)\b", q, re.I
            )
            or (
                questions[0].startswith(("Who ", "Which "))
                and re.search(r"\b(first|last|more|less|fewer)\b", q, re.I)
            )
        )
    ):
        return parts
    return []


class Search:
    def __init__(self, docs):
        self.index = BM25Index(
            docs, cpu_backend="numpy", max_threads=4, stopwords=ENGLISH_STOPWORDS
        )
        self.terms = [set(self.index.tokenize(x)) for x in docs]
        self.df = Counter(t for terms in self.terms for t in terms)
        self.unique = {}
        for i, x in enumerate(docs):
            for name in set(subjects(x)):
                self.unique[name] = None if name in self.unique else i

    def lookup(self, part):
        hits = {self.unique.get(s) for s in subjects(part)} - {None}
        return next(iter(hits)) if len(hits) == 1 else None

    def rank(self, questions, order, arm):
        top = order[:3]
        parts = parts_of(questions)
        trace = []
        if arm == "one" or not parts:
            return dict(ids=top, trace=trace)
        anchors = [self.lookup(p) for p in parts]

        # Keep the joint leader. Reserve one slot per subject when absent.
        def insert(hits):
            return list(
                dict.fromkeys([order[0]] + [i for i in hits if i is not None] + top)
            )[:3]

        if any(i is not None for i in anchors):
            trace.append("lookup")
            if any(i is not None and i not in top for i in anchors):
                top = insert(anchors)
        if arm == "lookup":
            return dict(ids=top, trace=trace)
        unresolved = []
        for j, part in enumerate(parts):
            if anchors[j] is not None:
                continue
            terms = {t for t in self.index.tokenize(part) if self.df[t]}
            if not terms:
                continue
            # Prefer distinct rare words over raw repetition within a passage.
            weights = {t: 1 / self.df[t] ** 0.5 for t in terms}
            total = sum(weights[t] for t in sorted(terms))

            def score(i):
                return sum(weights[t] for t in sorted(terms & self.terms[i])) / total

            best = max(top, key=score)
            if score(best) < 0.70:
                trace.append("rerank")
                # Lookup can displace the third passage. Keep it eligible.
                best = max(dict.fromkeys(top + order), key=score)
                if score(best) < 0.70:
                    unresolved.append(j)
            anchors[j] = best
        if "rerank" in trace and any(i is not None and i not in top for i in anchors):
            top = insert(anchors)
        if arm == "split" and unresolved:
            # Literal subquestions only, no generated terms or reference-driven retries.
            trace.append("split")
            ids, scores = self.index.search([parts[j] for j in unresolved], k=1)
            for j, i, s in zip(unresolved, ids.ravel(), scores.ravel(), strict=True):
                if s > 0:
                    anchors[j] = int(i)
            if any(i is not None and i not in top for i in anchors):
                top = insert(anchors)
        return dict(ids=top, trace=trace)

    def batch(self, questions, arm):
        ids, _ = self.index.search([" ".join(q) for q in questions], k=12)
        rows = [
            self.rank(q, r, arm) for q, r in zip(questions, ids.tolist(), strict=True)
        ]
        for row in rows:
            if len(set(row["ids"])) != 3 or not all(
                0 <= i < len(self.terms) for i in row["ids"]
            ):
                raise ValueError("corrupt ranking")
        return rows


def prompt(parts, docs, row):
    return (
        "Use only the numbered passages. Answer each question in order. Copy a minimal exact text span for each answer and give its passage number (1 to 3). If unsupported or absent, use an empty string and source 0. Use answer and source for question 1, answer2 and source2 for question 2. If there is only one question leave answer2 empty and source2 zero.\n"
        + "\n".join(f"Question {j+1}: {q}" for j, q in enumerate(parts))
        + "\n\n"
        + "\n\n".join(f"[{j+1}] {docs[i]}" for j, i in enumerate(row["ids"]))
    )


def wave(engine, data, search, questions, arm):
    if engine:
        engine.clear_prefix_cache()
    start = perf_counter()
    rows = search.batch(questions, arm)
    found = perf_counter()
    active = 1  # NumPy BM25.score_all scores one request at a time.
    waves = None
    if engine:
        schema = dict(
            type="object",
            additionalProperties=False,
            required=["answer", "source", "answer2", "source2"],
            properties={
                k: (
                    {"type": "string"}
                    if k.startswith("answer")
                    else {"type": "integer", "enum": [0, 1, 2, 3]}
                )
                for k in ("answer", "source", "answer2", "source2")
            },
        )
        prompts = [
            prompt(parts, data["docs"], row)
            for parts, row in zip(questions, rows, strict=True)
        ]
        result = engine.generate_batch(
            prompts,
            json_schema=schema,
            mode="gpu",
            batch_size=len(rows),
            temperature=0,
            max_tokens=96,
        )
        waves = result.stats.get("waves")
        active = result.stats.get("peak_active_slots") or (
            len(rows) if waves == 1 or len(rows) == 1 else None
        )
        for row, item in zip(rows, result.items, strict=True):
            if item.prompt_tokens > 2048:
                raise ValueError("prompt overflow")
            row.update(
                reply=item.parsed,
                valid=bool(item.valid_schema and item.finish_reason == "stop"),
                tokens=item.prompt_tokens,
                finish=item.finish_reason,
            )
    return dict(
        admitted=len(rows),
        active=active,
        waves=waves,
        elapsed=perf_counter() - start,
        retrieval=found - start,
        rows=rows,
    )


def run(inputs, out, engine=None):
    for name, data in inputs.items():
        if engine and name not in ("unseen", "replay"):
            continue
        start = perf_counter()
        search = Search(data["docs"])
        out["build"][name] = perf_counter() - start
        questions = data["questions"]
        wave(engine, data, search, questions[:1], "one")
        for width in WIDTHS:
            # Compare the same questions at every width, including generation.
            count = len(questions)
            for rep, arms in enumerate((ARMS, ARMS[::-1])):
                for arm in arms:
                    for i in range(0, count, width):
                        batch = wave(
                            engine,
                            data,
                            search,
                            questions[i : min(i + width, count)],
                            arm,
                        )
                        out["batches"].append(
                            dict(
                                dataset=name,
                                requested=width,
                                rep=rep,
                                arm=arm,
                                start=i,
                                **batch,
                            )
                        )
                    print(name, width, rep, arm, flush=True)
            save(out)


def save(out):
    from fast_worker.placement import read_darwin_pid_rusage

    usage = read_darwin_pid_rusage(os.getpid())
    out.update(
        peak=usage["lifetime_max_phys_footprint_bytes"],
        current=usage["phys_footprint_bytes"],
    )
    Path("result.json").write_text(json.dumps(out, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    raw = args.inputs.read_bytes()
    inputs = json.loads(raw)
    out = dict(
        job=os.environ["FAST_WORKER_JOB_ID"],
        inputs=sha256(raw).hexdigest(),
        driver=sha256(Path(__file__).read_bytes()).hexdigest(),
        macos=platform.mac_ver()[0],
        python=platform.python_version(),
        numpy=np.__version__,
        build={},
        batches=[],
    )
    if args.generate:
        from fast_gemma4 import cli
        from importlib.metadata import version

        out["mlx"] = version("mlx")
        args = cli.build_parser().parse_args(
            [
                "generate",
                "--mode=gpu",
                "--no-warmup",
                "--temperature=0",
                "--max-tokens=96",
            ]
        )
        start = perf_counter()
        with closing(cli._make_engine(args)) as engine:
            out.update(
                model=Path(engine.model.model_dir).name, load=perf_counter() - start
            )
            if out["model"] != "31512dab743c73974a99795270031a6f85072d94":
                raise ValueError("unexpected model revision")
            run(inputs, out, engine)
    else:
        run(inputs, out)
    save(out)


if __name__ == "__main__":
    main()
