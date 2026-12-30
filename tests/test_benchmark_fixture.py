from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict, cast

import pytest

from benchmarks.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from ranksmith import (
    AcuRankStrategy,
    AzureOpenAIReranker,
    DealRankStrategy,
    Document,
    ListwiseStrategy,
    PairwiseStrategy,
    SetwiseStrategy,
    TourRankStageConfig,
    TourRankStrategy,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "reranking_smoke_fixture.jsonl"


class FixtureDocument(TypedDict):
    id: str
    title: str
    text: str


class FixtureCase(TypedDict):
    schema_version: int
    fixture_id: str
    dataset: str
    source: str
    license: str
    query_id: str
    query: str
    documents: list[FixtureDocument]
    qrels: dict[str, int]


class RelevanceProvider:
    def __init__(self, qrels: dict[str, int]) -> None:
        self.qrels = qrels
        self.calls: list[list[str]] = []

    def rank(self, query: str, documents: list[Document]) -> str:
        del query
        ids = [document.id or "" for document in documents]
        self.calls.append(ids)
        ranking = sorted(
            range(len(documents)),
            key=lambda index: (-self.qrels.get(ids[index], 0), index),
        )
        return json.dumps({"ranking": [index + 1 for index in ranking]})


class PairwiseRelevanceProvider:
    def __init__(self, qrels: dict[str, int]) -> None:
        self.qrels = qrels
        self.calls: list[tuple[str, str]] = []

    def compare(self, query: str, document_a: Document, document_b: Document) -> str:
        del query
        id_a = document_a.id or ""
        id_b = document_b.id or ""
        self.calls.append((id_a, id_b))
        if self.qrels.get(id_a, 0) >= self.qrels.get(id_b, 0):
            return json.dumps({"winner": "A"})
        return json.dumps({"winner": "B"})


class SelectionRelevanceProvider:
    def __init__(self, qrels: dict[str, int]) -> None:
        self.qrels = qrels
        self.calls: list[list[str]] = []

    def select(self, query: str, documents: list[Document], top_m: int) -> str:
        del query
        ids = [document.id or "" for document in documents]
        self.calls.append(ids)
        selected = sorted(
            range(len(documents)),
            key=lambda index: (-self.qrels.get(ids[index], 0), index),
        )[:top_m]
        return json.dumps({"selected": [index + 1 for index in selected]})


def test_reranking_smoke_fixture_schema_is_valid() -> None:
    cases = _load_fixture_cases()

    assert cases
    for case in cases:
        assert case["schema_version"] == 1
        assert case["fixture_id"]
        assert case["query"]
        assert case["documents"]
        assert case["qrels"]
        document_ids = [document["id"] for document in case["documents"]]
        assert len(document_ids) == len(set(document_ids))
        assert set(case["qrels"]).issubset(document_ids)
        assert all(score > 0 for score in case["qrels"].values())
        assert all(document["title"] for document in case["documents"])
        assert all(document["text"] for document in case["documents"])


def test_metrics_have_known_values() -> None:
    qrels = {"a": 3, "b": 2}

    assert ndcg_at_k(["a", "b", "c"], qrels, 3) == pytest.approx(1.0)
    assert mrr_at_k(["a", "b", "c"], qrels, 3) == pytest.approx(1.0)
    assert recall_at_k(["a", "b", "c"], qrels, 3) == pytest.approx(1.0)

    assert ndcg_at_k(["c", "b", "a"], qrels, 3) == pytest.approx(0.6480408150365517)
    assert mrr_at_k(["c", "b", "a"], qrels, 3) == pytest.approx(0.5)
    assert recall_at_k(["c", "b", "a"], qrels, 2) == pytest.approx(0.5)


def test_metrics_reject_invalid_k() -> None:
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 1}, 0)
    with pytest.raises(ValueError):
        mrr_at_k(["a"], {"a": 1}, 0)
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a": 1}, 0)


def test_rankgpt_sliding_window_with_real_fixture_reaches_relevant_docs() -> None:
    for case in _load_fixture_cases():
        provider = RelevanceProvider(case["qrels"])
        reranker = AzureOpenAIReranker(
            api_key="key",
            azure_endpoint="https://example.openai.azure.com",
            azure_deployment="gpt-4o-mini",
            model_client=provider,
            strategy=ListwiseStrategy(window_size=3, stride=2),
        )
        documents = [
            Document(
                id=document["id"],
                text=f"{document['title']}\n\n{document['text']}",
            )
            for document in case["documents"]
        ]

        results = reranker.rerank(case["query"], documents)
        ranked_ids = [result.document.id or "" for result in results]

        assert ndcg_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert mrr_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert recall_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert provider.calls[0] == [
            document["id"] for document in case["documents"][2:5]
        ]


def test_pairwise_prp_sliding_k_with_real_fixture_reaches_relevant_docs() -> None:
    for case in _load_fixture_cases():
        provider = PairwiseRelevanceProvider(case["qrels"])
        reranker = AzureOpenAIReranker(
            api_key="key",
            azure_endpoint="https://example.openai.azure.com",
            azure_deployment="gpt-4o-mini",
            model_client=provider,
            strategy=PairwiseStrategy(passes=2),
        )
        documents = [
            Document(
                id=document["id"],
                text=f"{document['title']}\n\n{document['text']}",
            )
            for document in case["documents"]
        ]

        results = reranker.rerank(case["query"], documents)
        ranked_ids = [result.document.id or "" for result in results]

        assert ndcg_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert mrr_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert recall_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert len(provider.calls) == 2 * 2 * (len(documents) - 1)


def test_dealrank_with_real_fixture_reaches_relevant_docs() -> None:
    for case in _load_fixture_cases():
        provider = RelevanceProvider(case["qrels"])
        documents = [
            Document(
                id=document["id"],
                text=f"{document['title']}\n\n{document['text']}",
            )
            for document in case["documents"]
        ]
        reranker = AzureOpenAIReranker(
            api_key="key",
            azure_endpoint="https://example.openai.azure.com",
            azure_deployment="gpt-4o-mini",
            model_client=provider,
            # Smaller than the case, so the hands and the final call both run.
            strategy=DealRankStrategy(window_size=len(documents) - 1),
        )

        results = reranker.rerank(case["query"], documents)
        ranked_ids = [result.document.id or "" for result in results]

        assert ndcg_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert mrr_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert recall_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert len(provider.calls) == 3


def test_tourrank_with_real_fixture_reaches_relevant_docs() -> None:
    for case in _load_fixture_cases():
        provider = SelectionRelevanceProvider(case["qrels"])
        reranker = AzureOpenAIReranker(
            api_key="key",
            azure_endpoint="https://example.openai.azure.com",
            azure_deployment="gpt-4o-mini",
            model_client=provider,
            strategy=TourRankStrategy(
                rounds=2,
                stage_configs=(
                    TourRankStageConfig(
                        group_count=1,
                        group_size=len(case["documents"]),
                        selected_count=2,
                    ),
                ),
            ),
        )
        documents = [
            Document(
                id=document["id"],
                text=f"{document['title']}\n\n{document['text']}",
            )
            for document in case["documents"]
        ]

        results = reranker.rerank(case["query"], documents)
        ranked_ids = [result.document.id or "" for result in results]

        assert ndcg_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert mrr_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert recall_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert len(provider.calls) == 2


def test_setwise_heapsort_with_real_fixture_reaches_relevant_docs() -> None:
    for case in _load_fixture_cases():
        provider = SelectionRelevanceProvider(case["qrels"])
        reranker = AzureOpenAIReranker(
            api_key="key",
            azure_endpoint="https://example.openai.azure.com",
            azure_deployment="gpt-4o-mini",
            model_client=provider,
            strategy=SetwiseStrategy(set_size=3),
        )
        documents = [
            Document(
                id=document["id"],
                text=f"{document['title']}\n\n{document['text']}",
            )
            for document in case["documents"]
        ]

        results = reranker.rerank(case["query"], documents)
        ranked_ids = [result.document.id or "" for result in results]

        assert ndcg_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert mrr_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert recall_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert provider.calls


def test_acurank_with_real_fixture_reaches_relevant_docs() -> None:
    for case in _load_fixture_cases():
        provider = RelevanceProvider(case["qrels"])
        reranker = AzureOpenAIReranker(
            api_key="key",
            azure_endpoint="https://example.openai.azure.com",
            azure_deployment="gpt-4o-mini",
            model_client=provider,
            strategy=AcuRankStrategy(
                target_rank=3,
                window_size=len(case["documents"]),
                uncertain_threshold=1,
                max_adaptive_reranker_calls=0,
            ),
        )
        documents = [
            Document(
                id=document["id"],
                text=f"{document['title']}\n\n{document['text']}",
            )
            for document in case["documents"]
        ]

        results = reranker.rerank(case["query"], documents)
        ranked_ids = [result.document.id or "" for result in results]

        assert ndcg_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert mrr_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert recall_at_k(ranked_ids, case["qrels"], 3) == pytest.approx(1.0)
        assert len(provider.calls) == 1


def _load_fixture_cases() -> list[FixtureCase]:
    cases: list[FixtureCase] = []
    for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines():
        cases.append(cast(FixtureCase, json.loads(line)))
    return cases
