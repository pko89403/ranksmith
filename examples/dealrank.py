#!/usr/bin/env python
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

# 저장소 루트에서 바로 실행할 수 있도록 src 경로를 추가합니다.
# 패키지를 설치한 사용자는 아래 두 줄이 필요하지 않습니다.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ranksmith import (  # noqa: E402
    AsyncAzureOpenAIReranker,
    AsyncDealRankStrategy,
    Document,
)

RELEVANCE = {"doc_007": 3, "doc_042": 2, "doc_099": 1}


class RelevanceRankClient:
    """예제용 fake model client. 실제 서비스에서는 AsyncModelClient를 씁니다."""

    def __init__(self) -> None:
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    async def rank(self, query: str, documents: list[Document]) -> str:
        del query
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0)  # 실제 API 대기를 대신합니다.
        self.in_flight -= 1
        order = sorted(
            range(len(documents)),
            key=lambda index: RELEVANCE.get(documents[index].id or "", 0),
            reverse=True,
        )
        return json.dumps({"ranking": [index + 1 for index in order]})


async def main() -> None:
    # 문서는 검색 순위대로 넣습니다. 이 순서가 hand 구성을 정합니다.
    documents = [
        Document(id=f"doc_{index:03d}", text=f"검색 결과 {index}")
        for index in range(100)
    ]
    model_client = RelevanceRankClient()
    reranker = AsyncAzureOpenAIReranker(
        api_key="example-key",
        azure_endpoint="https://example.openai.azure.com",
        azure_deployment="example-deployment",
        model_client=model_client,  # type: ignore[arg-type]
        strategy=AsyncDealRankStrategy(),
    )

    print("DealRank example")
    for result in await reranker.rerank("query", documents, top_k=3):
        print(
            f"dealrank rank={result.rank:02d} id={result.document.id} "
            f"finalist={result.metadata['finalist']} "
            f"original_index={result.original_index}"
        )
    print(f"rank_calls={model_client.calls}")
    print(f"max_concurrent_calls={model_client.max_in_flight}")


if __name__ == "__main__":
    asyncio.run(main())
