"""Create inference inputs and a separate local answer key, after fs_4aqu/replay.py."""

import json
import random
import re
import sys
from hashlib import sha256
from pathlib import Path

from fast_shared.outcome_eval.hub_loader import (
    load_legalbench_rag,
    load_nanobeir_subset,
)


def norm(text):
    return " ".join(re.findall(r"\w+", text.replace("_", " ").casefold()))


def unseen(raw, replay, previous):
    """Sample by article before retrieval. Withhold whole articles for absent cases."""
    if (
        sha256(raw).hexdigest()
        != "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
    ):
        raise ValueError("expected SQuAD train-v1.1")
    articles = json.loads(raw)["data"]
    used = {norm(x) for x in replay["docs"]}
    questions = {norm(q) for case in replay["questions"] for q in case}
    titles = set()
    for path in previous:
        prior = json.loads(path.read_text())
        titles.update(norm(t) for t, _, _ in prior["docs"])
        used.update(norm(x) for _, _, x in prior["docs"])
        questions.update(norm(q) for _, q in prior["qs"])
    rng = random.Random(7007)
    rng.shuffle(articles)
    pool = []
    for article in articles:
        ps = article["paragraphs"]
        if norm(article["title"]) in titles or any(
            norm(p["context"]) in used
            or any(norm(q["question"]) in questions for q in p["qas"])
            for p in ps
        ):
            continue
        rng.shuffle(ps)
        for p in ps:
            x = p["context"]
            choices = [
                q
                for q in p["qas"]
                if len(q["question"]) <= 110 and 2 <= len(q["answers"][0]["text"]) <= 36
            ]
            if 160 <= len(x) <= 640 and choices and norm(x) not in used:
                q = rng.choice(choices)
                ans = q["answers"][0]
                if norm(q["question"]) in questions or not norm(ans["text"]):
                    continue
                pool.append(
                    (
                        article["title"],
                        x,
                        dict(
                            question=q["question"],
                            uid=q["id"],
                            answer=ans["text"],
                            offset=ans["answer_start"],
                        ),
                    )
                )
                used.add(norm(x))
                questions.add(norm(q["question"]))
    docs = [x for _, x, _ in pool[:416]]
    blocked = {t for t, _, _ in pool[:416]}
    corpus = norm(" ".join(docs))
    present = [
        dict(p, source=i)
        for i, (_, _, p) in enumerate(pool[:416])
        if corpus.count(norm(p["answer"])) == 1
    ]
    absent = []
    for t, _, p in pool[416:]:
        if (
            t not in blocked
            and len(p["answer"]) >= 8
            and norm(p["answer"]) not in corpus
        ):
            absent.append(dict(p, source=None))
            blocked.add(t)
    rng.shuffle(present)
    cases = []
    for _ in range(16):
        cases.extend(
            [
                [present.pop(), present.pop()],
                [present.pop()],
                [absent.pop()],
                [present.pop(), present.pop()],
            ]
        )
    return dict(docs=docs, questions=[[p["question"] for p in c] for c in cases]), cases


def nano(name):
    data = load_nanobeir_subset(name, local_files_only=True)
    ids = list(data["corpus"])
    pos = {doc: i for i, doc in enumerate(ids)}
    refs = {
        q: [pos[i] for i, s in data["qrels"][q].items() if s > 0]
        for q in data["queries"]
    }
    if not all(refs.values()):
        raise ValueError("empty qrels")
    return dict(
        docs=list(data["corpus"].values()),
        questions=[[q] for q in data["queries"].values()],
    ), dict(ids=ids, refs=refs)


def legal():
    data = load_legalbench_rag(local_files_only=True)
    docs = []
    spans = []
    for doc, text in data["corpus_texts"].items():
        for i in range(0, len(text), 1024):
            docs.append(Path(doc).stem + "\n" + text[i : i + 1024])
            spans.append((doc, i, min(i + 1024, len(text))))
    qs = data["queries"]
    return dict(docs=docs, questions=[[q["query"]] for q in qs]), dict(
        spans=spans, refs={q["id"]: q["gold_spans"] for q in qs}
    )


if __name__ == "__main__":
    root = Path(sys.argv[2])
    inputs = {"replay": json.loads((root / "replay/inputs.json").read_text())}
    gold = {"replay": json.loads((root / "replay/gold.json").read_text())}
    inputs["unseen"], gold["unseen"] = unseen(
        Path(sys.argv[1]).read_bytes(), inputs["replay"], map(Path, sys.argv[3:])
    )
    for name in ("NanoSciFact", "NanoHotpotQA", "LegalBench"):
        inputs[name], gold[name] = legal() if name == "LegalBench" else nano(name)
        print(
            name,
            len(inputs[name]["docs"]),
            len(inputs[name]["questions"]),
            inputs[name]["docs"][0][:120],
            inputs[name]["questions"][0],
        )
    for name, data in (("inputs", inputs), ("gold", gold)):
        path = root / (name + ".json")
        path.write_text(json.dumps(data))
        print(name, path.stat().st_size, sha256(path.read_bytes()).hexdigest())
