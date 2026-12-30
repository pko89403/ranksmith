# Reference: DealRank

## Source
- Paper: Deal With It: On Better Schedules for Listwise Reranking (arXiv:2611.22392)
- Blog: https://www.mixedbread.com/blog/dealrank
- Repo: https://github.com/mixedbread-ai/dealrank
- License: 코드는 Apache-2.0. ranksmith(MIT)에는 코드를 복사하지 않는다.
- 확인 범위: 블로그와 repo의 `schedules/dealrank.py`, `partition.py`, `result.py`를 읽었다. 논문은 본문 발췌로 확인했고 증명은 검토하지 않았다. PDF는 리포에 저장하지 않았다.

## 적용 영역
- Listwise reranking
- 병렬 호출 schedule

## 핵심 메커니즘
1. 후보 `N`개를 검색 순위대로 `H = ceil(N / window)`개 묶음(hand)에 하나씩 번갈아 넣는다.
2. 모든 hand를 동시에 listwise ranking한다.
3. hand마다 상위 `quota`개만 finalist로 남긴다.
4. finalist를 listwise call 한 번으로 정렬한다.

`N=100`, `window=20`, `quota=4`이면 6 calls, 2 rounds다. 같은 조건의 sliding window(`stride=10`)는 9 calls, 9 rounds다.

번갈아 나누면 hand마다 검색 상위 `H * quota`개 중 정확히 `quota`개가 들어간다. 그래서 검색 상위 문서끼리 한 hand에 몰려 탈락하는 일을 줄인다. 논문 Proposition 2는 `H * quota <= window`를 조건으로 둔다.

탈락 문서도 최종 순위에 남는다. 논문의 순서는 "place in their hand, then by retriever rank"다. final call에 넣는 finalist의 순서도 같다.

## ranksmith 매핑
- Strategy: `DealRankStrategy`, `AsyncDealRankStrategy`
- Algorithm: `dealrank`
- ModelClient contract: 기존 `rank()`를 그대로 쓴다.
- Public API 영향: 위 Strategy 두 개 추가
- Error 동작: `H * quota > window`이면 `RerankInputError`, 잘못된 ranking은 `RerankParseError`
- 추가할 테스트: `docs/specs/spec_dealrank.md` 6절

## 현재 설계와 충돌
- 공식 구현은 finalist가 final call보다 많으면 초과분을 LLM 비교 없이 뺀다. ranksmith의 "숨은 truncation 금지"와 충돌하므로 fast fail로 바꾼다.
- 공식 구현은 잘못된 ranking을 repair한다. ranksmith는 strict parsing을 유지한다.

## Do Not Copy
- 외부 DealRank repository 구현 코드를 복사하지 않는다.
- 공개된 알고리즘 설명만 ranksmith의 strict JSON 정책에 맞게 재구현한다.

## 부족한 정보
- 논문은 `N`이 `window`의 배수가 아닌 경우를 설명하지 않는다. 공식 구현은 같은 round-robin으로 나누며, hand 크기는 최대 1개 차이 난다.
- 논문은 `N=100`(`quota=4`)과 `N=500`, `N=1000`(3 rounds) 외의 quota를 권장하지 않는다. 공식 구현의 기본값은 `window // H`다.
