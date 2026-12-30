from __future__ import annotations

import asyncio
import json
import math
import random

import pytest

from ranksmith import (
    AsyncAzureOpenAIReranker,
    AsyncDealRankStrategy,
    AzureOpenAIReranker,
    DealRankStrategy,
    Document,
    DocumentTooLongError,
    RerankInputError,
    RerankParseError,
    RerankProviderError,
    RerankResult,
)

TIMEOUT_SECONDS = 5


def _documents(count: int) -> list[Document]:
    return [Document(id=str(index), text=f"document {index}") for index in range(count)]


def _shuffled_relevance(count: int, seed: int = 0) -> dict[int, int]:
    """Map each original index to its true place (0 is the best)."""
    places = list(range(count))
    random.Random(seed).shuffle(places)
    return dict(enumerate(places))


class RankByPlaceClient:
    """Fake model that ranks every call by one fixed order."""

    def __init__(self, places: dict[int, int] | None = None) -> None:
        self.places = places or {}
        self.calls: list[list[int]] = []

    def rank(self, query: str, documents: list[Document]) -> str:
        del query
        indexes = [int(document.id or "") for document in documents]
        self.calls.append(indexes)
        return self.response(indexes)

    def response(self, indexes: list[int]) -> str:
        order = sorted(
            range(len(indexes)),
            key=lambda local: self.places.get(indexes[local], indexes[local]),
        )
        return json.dumps({"ranking": [local + 1 for local in order]})


class AsyncRankByPlaceClient(RankByPlaceClient):
    def __init__(self, places: dict[int, int] | None = None) -> None:
        super().__init__(places)
        self.in_flight = 0
        self.max_in_flight = 0
        self.in_flight_at_start: list[int] = []

    async def rank(self, query: str, documents: list[Document]) -> str:  # type: ignore[override]
        self.in_flight_at_start.append(self.in_flight)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0.01)
            return super().rank(query, documents)
        finally:
            self.in_flight -= 1


def _rerank(
    strategy: DealRankStrategy,
    client: object,
    count: int,
    top_k: int | None = None,
) -> list[RerankResult]:
    reranker = AzureOpenAIReranker(model_client=client, strategy=strategy)  # type: ignore[arg-type]
    return reranker.rerank("query", _documents(count), top_k=top_k)


async def _rerank_async(
    strategy: AsyncDealRankStrategy,
    client: object,
    count: int,
) -> list[RerankResult]:
    reranker = AsyncAzureOpenAIReranker(model_client=client, strategy=strategy)  # type: ignore[arg-type]
    return await asyncio.wait_for(
        reranker.rerank("query", _documents(count)),
        TIMEOUT_SECONDS,
    )


def _indexes(results: list[RerankResult]) -> list[int]:
    return [result.original_index for result in results]


def test_dealrank_deals_100_candidates_round_robin_into_five_hands() -> None:
    client = RankByPlaceClient(_shuffled_relevance(100))

    _rerank(DealRankStrategy(), client, 100)

    assert client.calls[:5] == [list(range(hand, 100, 5)) for hand in range(5)]
    assert [len(call) for call in client.calls] == [20] * 6


def test_dealrank_final_call_gets_the_top_four_of_each_hand() -> None:
    places = _shuffled_relevance(100)
    client = RankByPlaceClient(places)

    results = _rerank(DealRankStrategy(), client, 100)

    ranked_hands = [
        sorted(range(hand, 100, 5), key=lambda index: places[index])
        for hand in range(5)
    ]
    # Input order of the final call: place in the hand, then retriever rank.
    expected_finalists = [
        index
        for place in range(4)
        for index in sorted(hand[place] for hand in ranked_hands)
    ]
    expected_eliminated = [
        index
        for place in range(4, 20)
        for index in sorted(hand[place] for hand in ranked_hands)
    ]
    assert client.calls[5] == expected_finalists
    assert _indexes(results) == [
        *sorted(expected_finalists, key=lambda index: places[index]),
        *expected_eliminated,
    ]


def test_dealrank_metadata_marks_documents_the_final_call_compared() -> None:
    results = _rerank(DealRankStrategy(), RankByPlaceClient(), 100)

    assert [result.rank for result in results] == list(range(1, 101))
    assert [result.metadata["finalist"] for result in results] == (
        [True] * 20 + [False] * 80
    )
    assert dict(results[0].metadata) == {
        "strategy": "dealrank",
        "algorithm": "dealrank",
        "hand_count": 5,
        "finalist": True,
    }


def test_dealrank_can_eliminate_a_good_document_from_a_crowded_hand() -> None:
    # The five best documents are all in hand 0, which has only four seats.
    best = [0, 5, 10, 15, 20]
    places = {index: index + 100 for index in range(100)}
    places.update({index: place for place, index in enumerate(best)})

    results = _rerank(DealRankStrategy(), RankByPlaceClient(places), 100)

    assert _indexes(results)[:4] == best[:4]
    assert _indexes(results).index(20) == 20
    assert results[20].metadata["finalist"] is False


@pytest.mark.parametrize(
    ("count", "expected_call_sizes"),
    [
        (0, []),
        (1, [1]),
        (20, [20]),
        (21, [11, 10, 20]),
        (41, [14, 14, 13, 18]),
        (100, [20] * 6),
        (101, [17] * 5 + [16, 18]),
        (400, [20] * 21),
    ],
)
def test_dealrank_call_sizes(count: int, expected_call_sizes: list[int]) -> None:
    client = RankByPlaceClient(_shuffled_relevance(count))

    results = _rerank(DealRankStrategy(), client, count)

    assert [len(call) for call in client.calls] == expected_call_sizes
    assert sorted(_indexes(results)) == list(range(count))


def test_dealrank_keeps_every_document_for_every_supported_count() -> None:
    window_size = 5
    for count in range(1, window_size**2 + 1):
        client = RankByPlaceClient(_shuffled_relevance(count, seed=count))

        results = _rerank(DealRankStrategy(window_size=window_size), client, count)

        hand_count = math.ceil(count / window_size)
        assert sorted(_indexes(results)) == list(range(count))
        assert len(client.calls) == (1 if hand_count == 1 else hand_count + 1)
        assert max(len(call) for call in client.calls) <= window_size
        # The best document wins its hand and the final call.
        assert client.places[results[0].original_index] == 0


def test_dealrank_small_pool_uses_one_call_and_marks_all_as_finalists() -> None:
    client = RankByPlaceClient({0: 2, 1: 0, 2: 1})

    results = _rerank(DealRankStrategy(), client, 3)

    assert _indexes(results) == [1, 2, 0]
    assert len(client.calls) == 1
    assert all(result.metadata["finalist"] for result in results)
    assert results[0].metadata["hand_count"] == 1


@pytest.mark.parametrize("top_k", [0, 1, 20, 30, 100, 200])
def test_dealrank_top_k_slices_the_full_order(top_k: int) -> None:
    places = _shuffled_relevance(100)
    full = _rerank(DealRankStrategy(), RankByPlaceClient(places), 100)

    results = _rerank(DealRankStrategy(), RankByPlaceClient(places), 100, top_k=top_k)

    assert _indexes(results) == _indexes(full)[:top_k]


def test_dealrank_explicit_quota_sets_the_number_of_finalists() -> None:
    client = RankByPlaceClient(_shuffled_relevance(100))

    results = _rerank(DealRankStrategy(quota=2), client, 100)

    assert len(client.calls[-1]) == 10
    assert sum(result.metadata["finalist"] for result in results) == 10


def test_dealrank_fails_before_any_call_when_finalists_exceed_the_window() -> None:
    client = RankByPlaceClient()

    with pytest.raises(RerankInputError, match=r"quota=4 keeps 24 finalists"):
        _rerank(DealRankStrategy(quota=4), client, 101)

    assert client.calls == []


def test_dealrank_fails_before_any_call_when_there_are_too_many_documents() -> None:
    client = RankByPlaceClient()

    with pytest.raises(RerankInputError, match="at most 400 documents"):
        _rerank(DealRankStrategy(), client, 401)

    assert client.calls == []


def test_dealrank_ignores_quota_when_one_window_is_enough() -> None:
    client = RankByPlaceClient()

    results = _rerank(DealRankStrategy(quota=19), client, 20)

    assert len(results) == 20
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"window_size": 1}, "window_size"),
        ({"quota": 0}, "quota"),
        ({"quota": 20}, "quota"),
        ({"max_document_chars": 0}, "max_document_chars"),
    ],
)
@pytest.mark.parametrize("strategy_cls", [DealRankStrategy, AsyncDealRankStrategy])
def test_dealrank_rejects_invalid_config(
    strategy_cls: type[DealRankStrategy] | type[AsyncDealRankStrategy],
    kwargs: dict[str, int],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        strategy_cls(**kwargs)


def test_async_dealrank_rejects_invalid_hand_parallelism() -> None:
    with pytest.raises(ValueError, match="hand_parallelism"):
        AsyncDealRankStrategy(hand_parallelism=0)


def test_dealrank_rejects_long_documents_before_any_call() -> None:
    client = RankByPlaceClient()

    with pytest.raises(DocumentTooLongError):
        _rerank(DealRankStrategy(max_document_chars=5), client, 100)

    assert client.calls == []


def test_dealrank_rejects_client_without_rank() -> None:
    with pytest.raises(RerankInputError, match="listwise rank"):
        _rerank(DealRankStrategy(), object(), 100)


def test_dealrank_invalid_ranking_fast_fails() -> None:
    class DuplicateRankingClient(RankByPlaceClient):
        def response(self, indexes: list[int]) -> str:
            return json.dumps({"ranking": [1] * len(indexes)})

    client = DuplicateRankingClient()

    with pytest.raises(RerankParseError):
        _rerank(DealRankStrategy(), client, 100)

    assert len(client.calls) == 1


def test_dealrank_failed_hand_is_a_provider_error() -> None:
    class FailingSecondHandClient(RankByPlaceClient):
        def response(self, indexes: list[int]) -> str:
            if indexes[0] == 1:
                raise TimeoutError("hand timeout")
            return super().response(indexes)

    client = FailingSecondHandClient()

    with pytest.raises(RerankProviderError, match="hand timeout"):
        _rerank(DealRankStrategy(), client, 100)

    assert len(client.calls) == 2


@pytest.mark.asyncio
async def test_async_dealrank_starts_all_hands_before_any_hand_finishes() -> None:
    class AllHandsBarrierClient(RankByPlaceClient):
        """Answer a hand only after all five hands have started."""

        def __init__(self) -> None:
            super().__init__()
            self.started = 0
            self.all_started = asyncio.Event()

        async def rank(  # type: ignore[override]
            self, query: str, documents: list[Document]
        ) -> str:
            self.started += 1
            if self.started == 5:
                self.all_started.set()
            await self.all_started.wait()
            return super().rank(query, documents)

    client = AllHandsBarrierClient()

    # Serial calls would wait forever, so the timeout would fail this test.
    results = await _rerank_async(AsyncDealRankStrategy(), client, 100)

    assert len(results) == 100
    assert client.started == 6


@pytest.mark.asyncio
async def test_async_dealrank_runs_two_rounds() -> None:
    client = AsyncRankByPlaceClient(_shuffled_relevance(100))

    await _rerank_async(AsyncDealRankStrategy(), client, 100)

    # Five overlapping hands, then a final call that starts after all of them.
    assert client.in_flight_at_start == [0, 1, 2, 3, 4, 0]


@pytest.mark.asyncio
async def test_async_dealrank_can_limit_hand_parallelism() -> None:
    client = AsyncRankByPlaceClient(_shuffled_relevance(100))

    await _rerank_async(AsyncDealRankStrategy(hand_parallelism=2), client, 100)

    assert client.max_in_flight == 2
    assert len(client.calls) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 1, 20, 21, 41, 100, 101, 400])
async def test_async_dealrank_matches_sync(count: int) -> None:
    places = _shuffled_relevance(count)

    sync_results = _rerank(DealRankStrategy(), RankByPlaceClient(places), count)
    async_results = await _rerank_async(
        AsyncDealRankStrategy(), AsyncRankByPlaceClient(places), count
    )

    assert async_results == sync_results


@pytest.mark.asyncio
async def test_async_dealrank_order_does_not_depend_on_completion_order() -> None:
    class ReverseCompletionClient(RankByPlaceClient):
        async def rank(  # type: ignore[override]
            self, query: str, documents: list[Document]
        ) -> str:
            first_index = int(documents[0].id or "")
            await asyncio.sleep(0.01 * max(0, 5 - first_index))
            return super().rank(query, documents)

    places = _shuffled_relevance(100)
    client = ReverseCompletionClient(places)

    results = await _rerank_async(AsyncDealRankStrategy(), client, 100)

    assert [call[0] for call in client.calls[:5]] == [4, 3, 2, 1, 0]
    assert results == _rerank(DealRankStrategy(), RankByPlaceClient(places), 100)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        (TimeoutError("hand timeout"), RerankProviderError),
        ('{"ranking": [1, 1]}', RerankParseError),
    ],
)
async def test_async_dealrank_cancels_other_hands_when_one_fails(
    failure: Exception | str,
    expected_error: type[Exception],
) -> None:
    class FailingFirstHandClient:
        def __init__(self) -> None:
            self.started = 0
            self.cancelled = 0

        async def rank(self, query: str, documents: list[Document]) -> str:
            del query
            self.started += 1
            if documents[0].id == "0":
                await asyncio.sleep(0.01)
                if isinstance(failure, Exception):
                    raise failure
                return failure
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
            raise AssertionError("unreachable")

    client = FailingFirstHandClient()

    with pytest.raises(expected_error):
        await _rerank_async(AsyncDealRankStrategy(), client, 100)

    assert client.started == 5
    assert client.cancelled == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strategy", "count"),
    [(AsyncDealRankStrategy(quota=4), 101), (AsyncDealRankStrategy(), 401)],
)
async def test_async_dealrank_fails_before_any_call_when_finalists_do_not_fit(
    strategy: AsyncDealRankStrategy,
    count: int,
) -> None:
    client = AsyncRankByPlaceClient()

    with pytest.raises(RerankInputError):
        await _rerank_async(strategy, client, count)

    assert client.calls == []
