"""Check the actual text sent to the reranker, including adjacent passages."""

from typing import Any

import numpy as np
import pytest

from fast_shared import BM25Index, CompactRetrievalIndex, GenRMRerankFusion, HybridRetrievalPipeline

_IDS = ["a#0", "a#1", "a#2", "b#0", "b#1"]
_TEXT = ["DENIED_LEFT", "alpha target", "alpha context", "alpha unrelated", "DENIED_RIGHT"]
_VECS = np.eye(len(_IDS), 16, dtype=np.float32)
_MASK = np.array([False, True, True, True, False])


class _Recorder(GenRMRerankFusion):
    """Use production prompt formatting and batch dispatch with a CPU-only scorer."""

    def __init__(self, *, choice: bool = False) -> None:
        self.dispatch: list[str] = []
        self.cards: list[list[dict[str, Any]]] = []
        self.prompts: list[str] = []
        super().__init__(
            scorer=self,
            genrm_mode="choice" if choice else "pointwise",
            abstain_none_tau=0.8 if choice else None,
        )

    def score_yes_no_logprob(self, prompts, **kwargs):
        self.prompts.extend(prompts)
        return [0.05] * len(prompts)

    def rerank_passages_choice(self, **kwargs):
        pytest.fail("Singleton choice must use the yes/no prompt")

    def rerank(self, **kwargs):
        self.dispatch.append("scalar")
        self.cards.append(kwargs["candidates"])
        return super().rerank(**kwargs)

    def rerank_batch(self, **kwargs):
        self.dispatch.append("batch")
        self.cards.extend(kwargs["candidate_lists"])
        return super().rerank_batch(**kwargs)


def _pipeline(recorder, *, partitioned=False, titles=True, doc_ids=_IDS):
    def index(vecs):
        return CompactRetrievalIndex(vecs, mode="fp32", cpu_backend="numpy")

    if partitioned:
        # Adjacent global rows sit on different shards in a different local order.
        maps = [np.array([4, 2, 0]), np.array([3, 1])]
        dense = dict(dense_partitions=[index(_VECS[m]) for m in maps], dense_partition_doc_ids=maps)
    else:
        dense = dict(dense_index=index(_VECS))
    return HybridRetrievalPipeline(
        **dense,
        bm25_index=BM25Index(_TEXT, cpu_backend="numpy"),
        doc_ids=doc_ids,
        doc_texts=_TEXT,
        doc_titles=["Same title"] * len(_IDS) if titles else None,
        doc_headers=[f"Header {doc_id}" for doc_id in doc_ids],
        reranker=recorder,
    )


@pytest.mark.parametrize("mode", ["dense_rerank", "hybrid_rerank"])
@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("detailed", [False, True])
def test_scope_before_reranking(mode, partitioned, batched, detailed):
    recorder = _Recorder()
    pipeline = _pipeline(recorder, partitioned=partitioned)
    queries = ["alpha target", "alpha context"] if batched else "alpha target"
    vectors = _VECS[1:3] if batched else _VECS[1]
    scope = dict(allow_mask=_MASK) if detailed else dict(allow_ids=[1, 2, 3])
    if detailed:
        hits = pipeline.search_detailed(queries, vectors, mode=mode, k=5, **scope)
        for row in hits if batched else [hits]:
            assert sorted((hit.doc_idx, hit.doc_id) for hit in row) == list(enumerate(_IDS[1:4], 1))
    else:
        ids, scores = pipeline.search(queries, vectors, mode=mode, k=5, **scope)
        assert ids.shape == scores.shape
        for row in np.atleast_2d(ids):
            assert sorted(row.tolist()) == [-1, -1, 1, 2, 3]

    assert recorder.dispatch == ["batch" if batched else "scalar"]
    assert len(recorder.cards) == (2 if batched else 1)
    assert len(recorder.prompts) == 3 * len(recorder.cards)
    for prompt in recorder.prompts:
        assert "DENIED_LEFT" not in prompt
        assert "DENIED_RIGHT" not in prompt
    for cards in recorder.cards:
        by_idx = {card["doc_idx"]: card for card in cards}
        assert set(by_idx) == {1, 2, 3}
        for i, card in by_idx.items():
            assert card["id"] == _IDS[i]
            assert card["definition"] == _TEXT[i]
            assert card["header"] == f"Header {_IDS[i]}"
            assert card.get("prev_text") == (_TEXT[1] if i == 2 else None)
            assert card.get("next_text") == (_TEXT[2] if i == 1 else None)


@pytest.mark.parametrize("scope", [{"allow_ids": []}, {"allow_mask": np.zeros_like(_MASK)}])
def test_empty_scope_never_calls_reranker(scope):
    recorder = _Recorder()
    pipeline = _pipeline(recorder)
    args = (["alpha", "context"], _VECS[1:3])
    ids, _ = pipeline.search(*args, k=2, mode="hybrid_rerank", **scope)
    assert ids.tolist() == [[-1, -1], [-1, -1]]
    assert pipeline.search_detailed(*args, k=2, mode="dense_rerank", **scope) == [[], []]
    assert not recorder.dispatch


@pytest.mark.parametrize("scope", [{"allow_ids": [[1], [2]]}, {"allow_mask": [_MASK, ~_MASK]}])
def test_reject_mixed_batch_scopes(scope):
    recorder = _Recorder()
    pipeline = _pipeline(recorder)
    with pytest.raises(ValueError, match="1D"):
        pipeline.search(["alpha", "context"], _VECS[1:3], mode="hybrid_rerank", **scope)
    assert not recorder.dispatch


def test_single_eligible_passage_preserves_choice_abstention_without_titles():
    recorder = _Recorder(choice=True)
    hits = _pipeline(recorder, titles=False).search_detailed(
        "missing", _VECS[1], mode="dense_rerank", allow_ids=[1]
    )
    assert [(hit.doc_id, hit.rerank_decision) for hit in hits] == [("a#1", "abstain")]
    assert len(recorder.prompts) == 1
    assert _TEXT[1] in recorder.prompts[0]
    assert _TEXT[0] not in recorder.prompts[0]
    assert _TEXT[2] not in recorder.prompts[0]


def test_unrestricted_preserves_title_context_and_ranking():
    recorder = _Recorder()
    ids, _ = _pipeline(recorder).search("alpha", _VECS[2], k=5, mode="dense_rerank")
    assert ids.tolist() == [2, 0, 1, 3, 4]
    card = recorder.cards[0][0]
    assert (card["prev_text"], card["next_text"]) == (_TEXT[1], _TEXT[3])


@pytest.mark.parametrize(
    ("triplet", "expected_next"),
    [
        (["report#v1#0", "report#v2#1", "report#v2#2"], _TEXT[3]),
        (["report#v1", "report#v2", "report#v3"], None),
        (["#0", "#1", "#2"], None),
    ],
)
def test_restricted_context_requires_same_document_version(triplet, expected_next):
    recorder = _Recorder()
    pipeline = _pipeline(recorder, titles=False, doc_ids=["a", *triplet, "b"])
    pipeline.search("alpha", _VECS[2], mode="dense_rerank", allow_ids=[1, 2, 3])
    target = recorder.cards[0][0]
    assert target["doc_idx"] == 2
    assert "prev_text" not in target
    assert target.get("next_text") == expected_next
    assert _TEXT[1] not in recorder.prompts[0]


@pytest.mark.parametrize("mode", ["dense_rerank", "hybrid_rerank"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("detailed", [False, True])
@pytest.mark.parametrize("allowed", [[1], [0, 1]], ids=["denied", "outside-rerank-pool"])
def test_reject_reranker_injected_id(mode, batched, detailed, allowed):
    class InjectedID(_Recorder):
        def rerank(self, **kwargs):
            self.dispatch.append("scalar")
            assert [c["doc_idx"] for c in kwargs["candidates"]] == [1]
            return [{"doc_idx": 0, "rerankDecision": "exact"}]

        def rerank_batch(self, **kwargs):
            self.dispatch.append("batch")
            first, second = kwargs["candidate_lists"]
            assert [c["doc_idx"] for c in second] == [1]
            return [first, [{"doc_idx": 0, "rerankDecision": "exact"}]]

    recorder = InjectedID()
    pipeline = _pipeline(recorder)
    search = pipeline.search_detailed if detailed else pipeline.search
    queries = ["alpha target"] * 2 if batched else "alpha target"
    vectors = _VECS[[1, 1]] if batched else _VECS[1]
    with pytest.raises(ValueError, match="outside the rerank candidate pool"):
        search(queries, vectors, mode=mode, k=2, rerank_top_k=1, allow_ids=allowed)
    assert recorder.dispatch == ["batch" if batched else "scalar"]
