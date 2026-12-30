from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from dataclasses import dataclass

from ranksmith.errors import RerankInputError
from ranksmith.model import AsyncModelClient, ModelClient
from ranksmith.parsing import parse_ranking_response
from ranksmith.types import Document, RerankResult

from .common import (
    ensure_capability,
    validate_documents_max_chars,
    validate_top_k,
)


@dataclass(frozen=True)
class _DealRankConfigMixin:
    window_size: int = 20
    quota: int | None = None
    max_document_chars: int = 4000

    def __post_init__(self) -> None:
        if self.window_size < 2:
            raise ValueError("window_size must be greater than 1")
        if self.quota is not None and not 1 <= self.quota < self.window_size:
            raise ValueError(
                "quota must be greater than 0 and less than window_size, or None"
            )
        if self.max_document_chars < 1:
            raise ValueError("max_document_chars must be greater than 0")

    def _validate_documents(self, documents: Sequence[Document]) -> None:
        validate_documents_max_chars(
            documents,
            max_document_chars=self.max_document_chars,
        )

    def _deal_hands(self, document_count: int) -> list[list[int]]:
        """Deal retriever ranks round-robin, so no hand holds most of the top ones."""
        hand_count = math.ceil(document_count / self.window_size)
        return [
            list(range(hand_index, document_count, hand_count))
            for hand_index in range(hand_count)
        ]

    def _resolve_quota(self, document_count: int, hand_count: int) -> int:
        """Return the quota, or fail when the finalists cannot fit in one window."""
        if self.quota is None:
            quota = self.window_size // hand_count
            if quota < 1:
                raise RerankInputError(
                    f"DealRank supports at most {self.window_size**2} documents "
                    f"with window_size={self.window_size}, but received "
                    f"{document_count}. Reduce the candidates or increase "
                    "window_size."
                )
            return quota
        finalist_count = hand_count * self.quota
        if finalist_count > self.window_size:
            raise RerankInputError(
                f"quota={self.quota} keeps {finalist_count} finalists from "
                f"{hand_count} hands ({document_count} documents), exceeding "
                f"window_size={self.window_size}. Lower quota, set quota=None, "
                "reduce the candidates, or increase window_size."
            )
        return self.quota

    def _split_by_quota(
        self,
        ranked_hands: Sequence[Sequence[int]],
        quota: int,
    ) -> tuple[list[int], list[int]]:
        """Split documents into finalists and eliminated ones.

        Both lists are ordered by place in the hand, then by retriever rank.
        """
        ordered = [
            original_index
            for _, original_index in sorted(
                (place, original_index)
                for hand in ranked_hands
                for place, original_index in enumerate(hand)
            )
        ]
        # quota never exceeds the smallest hand, so every hand fills its quota.
        finalist_count = len(ranked_hands) * quota
        return ordered[:finalist_count], ordered[finalist_count:]

    def _build_results(
        self,
        documents: Sequence[Document],
        ranked_finalists: Sequence[int],
        eliminated: Sequence[int],
        *,
        hand_count: int,
        top_k: int | None,
    ) -> list[RerankResult]:
        results = [
            RerankResult(
                document=documents[original_index],
                rank=rank,
                original_index=original_index,
                metadata={
                    "strategy": "dealrank",
                    "algorithm": "dealrank",
                    "hand_count": hand_count,
                    "finalist": rank <= len(ranked_finalists),
                },
            )
            for rank, original_index in enumerate(
                [*ranked_finalists, *eliminated], start=1
            )
        ]
        return results if top_k is None else results[:top_k]


def _order_from_response(raw_response: str, indexes: Sequence[int]) -> list[int]:
    ranking = parse_ranking_response(raw_response, expected_count=len(indexes))
    return [indexes[number - 1] for number in ranking]


@dataclass(frozen=True)
class DealRankStrategy(_DealRankConfigMixin):
    """Rank dealt hands, then rank the best of each hand in one final call.

    `documents` must be in retriever order. This class runs the calls serially.
    Use `AsyncDealRankStrategy` to rank the hands at the same time.
    """

    def rerank(
        self,
        *,
        query: str,
        documents: Sequence[Document],
        model_client: ModelClient,
        top_k: int | None = None,
    ) -> list[RerankResult]:
        validate_top_k(top_k)
        self._validate_documents(documents)
        if not documents:
            return []

        model_client = ensure_capability(model_client, "listwise", "rank")
        hands = self._deal_hands(len(documents))
        eliminated: list[int] = []
        finalists = hands[0]
        if len(hands) > 1:
            quota = self._resolve_quota(len(documents), len(hands))
            ranked_hands = [
                self._rank(query, documents, hand, model_client) for hand in hands
            ]
            finalists, eliminated = self._split_by_quota(ranked_hands, quota)
        return self._build_results(
            documents,
            self._rank(query, documents, finalists, model_client),
            eliminated,
            hand_count=len(hands),
            top_k=top_k,
        )

    def _rank(
        self,
        query: str,
        documents: Sequence[Document],
        indexes: Sequence[int],
        model_client: ModelClient,
    ) -> list[int]:
        raw_response = model_client.rank(query, [documents[i] for i in indexes])
        return _order_from_response(raw_response, indexes)


@dataclass(frozen=True)
class AsyncDealRankStrategy(_DealRankConfigMixin):
    """Rank dealt hands concurrently, then rank the best of each in one call.

    `documents` must be in retriever order. `hand_parallelism` limits the number
    of hands ranked at the same time. `None` means no limit.
    """

    hand_parallelism: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.hand_parallelism is not None and self.hand_parallelism < 1:
            raise ValueError("hand_parallelism must be greater than 0")

    async def rerank(
        self,
        *,
        query: str,
        documents: Sequence[Document],
        model_client: AsyncModelClient,
        top_k: int | None = None,
    ) -> list[RerankResult]:
        validate_top_k(top_k)
        self._validate_documents(documents)
        if not documents:
            return []

        model_client = ensure_capability(model_client, "listwise", "rank")
        hands = self._deal_hands(len(documents))
        eliminated: list[int] = []
        finalists = hands[0]
        if len(hands) > 1:
            quota = self._resolve_quota(len(documents), len(hands))
            ranked_hands = await self._rank_hands(query, documents, hands, model_client)
            finalists, eliminated = self._split_by_quota(ranked_hands, quota)
        return self._build_results(
            documents,
            await self._rank(query, documents, finalists, model_client),
            eliminated,
            hand_count=len(hands),
            top_k=top_k,
        )

    async def _rank_hands(
        self,
        query: str,
        documents: Sequence[Document],
        hands: Sequence[Sequence[int]],
        model_client: AsyncModelClient,
    ) -> list[list[int]]:
        semaphore = asyncio.Semaphore(self.hand_parallelism or len(hands))

        async def rank_hand(hand: Sequence[int]) -> list[int]:
            async with semaphore:
                return await self._rank(query, documents, hand, model_client)

        tasks = [asyncio.create_task(rank_hand(hand)) for hand in hands]
        try:
            return await asyncio.gather(*tasks)
        finally:
            # After one hand fails, the other results are unusable. Cancel the
            # calls that still run, because gather() leaves them running.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _rank(
        self,
        query: str,
        documents: Sequence[Document],
        indexes: Sequence[int],
        model_client: AsyncModelClient,
    ) -> list[int]:
        raw_response = await model_client.rank(query, [documents[i] for i in indexes])
        return _order_from_response(raw_response, indexes)
