# Spec: DealRank

## 1. 개요 (Overview)
- **작업 목적**: 후보가 많을 때 listwise reranking의 순차 대기를 줄이는 built-in Strategy를 추가한다.
- **Reference**: `docs/wiki/references/dealrank.md`
- **상태**: `[ ] Draft` | `[x] In Progress` | `[ ] Completed`

### 기대 효과
`window_size=20`, 비교 대상은 `ListwiseStrategy`(`stride=10`)다. 호출 수와 round 수는 계산값이며, 품질과 latency는 ranksmith에서 측정하지 않았다.

| 후보 수 | ListwiseStrategy | DealRank 호출 | DealRank rounds |
| ---: | ---: | ---: | ---: |
| 20 이하 | 1 | 1 | 1 |
| 30 | 2 calls, 2 rounds | 3 | 2 |
| 40 | 3 calls, 3 rounds | 3 | 2 |
| 100 | 9 calls, 9 rounds | 6 | 2 |
| 200 | 19 calls, 19 rounds | 11 | 2 |

- 후보가 21~30개이면 round는 같고 호출만 1회 늘어난다. 이 구간은 `ListwiseStrategy`가 낫다.
- 후보가 100개를 넘으면 자동 `quota`가 3 이하로 줄어든다. 논문은 `quota`가 작을수록 좋은 문서가 탈락할 위험이 커진다고 보고한다.

### 승인된 결정

사용자가 2026-12-30에 아래 제안대로 승인했다.

| # | 결정 | 제안 | 이유 | 대안 |
| --- | --- | --- | --- | --- |
| 1 | Public API | `DealRankStrategy`, `AsyncDealRankStrategy`를 추가한다 | 순위 생성 절차가 sliding window와 다르다. `08_custom_strategy_extension.md`는 이때 새 Strategy를 만들라고 한다 | `ListwiseStrategy`에 옵션 추가 |
| 2 | `quota` 기본값 | `None`이면 `window_size // hand 수`로 정한다 | 후보 100개에서는 논문과 같은 4다. 다른 후보 수에서도 final window를 넘지 않는다 | 4로 고정. 후보가 101개 이상이면 항상 실패한다 |
| 3 | 너무 많은 후보 | `RerankInputError`로 실패한다. 기본 설정의 한계는 400개다 | 공식 구현처럼 초과 finalist를 빼면 "숨은 truncation 금지" 원칙을 어긴다 | 3 rounds 방식(hierarchical)까지 구현 |

## 2. 요구 사항 및 제약 (Requirements & Constraints)
- **입력 (Inputs)**
  - `documents`: 검색 순위대로 정렬된 `Sequence[Document]`. 입력 순서가 묶음을 정하므로 순서가 결과에 영향을 준다.
  - `window_size: int = 20`: 한 call에 넣는 최대 문서 수. 2 이상이다.
  - `quota: int | None = None`: hand마다 남기는 문서 수. 1 이상, `window_size` 미만이다.
  - `max_document_chars: int = 4000`
  - `hand_parallelism: int | None = None`: async 전용. `None`이면 모든 hand를 동시에 호출한다. rate limit이 있으면 정수로 제한한다.
- **출력 (Outputs)**
  - `list[RerankResult]`. 모든 후보를 반환하고, `top_k`가 있으면 마지막에 자른다.
  - `metadata`: `strategy="dealrank"`, `algorithm="dealrank"`, `hand_count`, `finalist`.
  - `finalist=False`는 final call이 비교하지 않은 문서라는 뜻이다. `top_k`가 finalist 수보다 크면 이 문서가 섞인다.
- **제약 사항 (Constraints)**
  - 기존 Strategy의 동작과 기본 Strategy를 바꾸지 않는다.
  - 새 의존성, 새 prompt, 새 `ModelClient` 메서드를 추가하지 않는다.
  - sync `DealRankStrategy`는 다른 sync Strategy처럼 직렬로 호출한다. 그래서 호출 수만 줄고, 2 rounds의 latency 이점은 async에서만 얻는다.

### 이번 범위에서 제외
- 3 rounds 방식(hierarchical). 기본 설정의 한계인 후보 400개를 넘을 때 필요하다.
- random, contiguous split. 논문의 비교 실험용이다.
- `scripts/evaluate_mteb_reranking.py` 통합과 README benchmark 수치. 실제 benchmark를 실행한 뒤에만 쓸 수 있다.

## 3. 상세 설계 (Architecture & Design)
### 동작 메커니즘
1. 후보가 `window_size` 이하이면 `rank()`를 한 번 호출하고 끝낸다.
2. hand 수 `H = ceil(N / window_size)`와 `quota`를 정한다.
3. `H * quota > window_size`이면 호출 전에 실패한다.
4. 후보를 round-robin으로 나눈다. hand 안에서는 검색 순위를 유지한다.
5. 모든 hand를 `rank()`로 정렬한다.
6. 모든 문서를 `(hand 안 순위, 검색 순위)`로 정렬한다. 이 순서에서 hand 안 순위가 `quota` 미만인 문서가 finalist다.
7. finalist를 `rank()` 한 번으로 정렬한다.
8. 탈락 문서를 6번 순서 그대로 뒤에 붙인다.

### 의사 코드 (Pseudo-code)
```python
def deal(count, window_size):
    hand_count = ceil(count / window_size)
    return [list(range(hand, count, hand_count)) for hand in range(hand_count)]

hands = deal(len(documents), window_size)
quota = self.quota if self.quota is not None else window_size // len(hands)
if quota < 1 or quota * len(hands) > window_size:
    raise RerankInputError(...)

ranked_hands = [rank(hand) for hand in hands]        # async: 동시에 호출
place = {index: p for hand in ranked_hands for p, index in enumerate(hand)}
by_place = sorted(place, key=lambda index: (place[index], index))
finalists = [index for index in by_place if place[index] < quota]
eliminated = [index for index in by_place if place[index] >= quota]
return rank(finalists) + eliminated
```

### 통합 지점 (Integration Points)
- `src/ranksmith/strategies/dealrank.py`: 새 Strategy 두 개
- `src/ranksmith/strategies/__init__.py`, `src/ranksmith/__init__.py`: export
- `src/ranksmith/azure.py`: built-in Strategy 목록. 빠지면 provider 오류가 `RerankStrategyError`로 잘못 분류된다.
- `scripts/compare_reranking.py`: opt-in 비교 대상과 호출 수 estimate
- `examples/dealrank.py`: fake provider 예제
- `README.md`, `README.ko.md`, `CHANGELOG.md`, `docs/wiki/`, `skills/ranksmith-advisor/`: 사용 문서

## 4. 재사용 및 모듈화 (Reusability & Modularization)
- `validate_top_k`, `validate_documents_max_chars`, `ensure_capability`, `parse_ranking_response`를 재사용한다.
- 나누기, quota 검증, 순서 합치기, 결과 생성은 공용 config mixin에 둔다. sync와 async는 `rank()` 호출 방식만 다르다.

## 5. 에러 핸들링 (Error Handling)

| 상황 | 동작 |
| --- | --- |
| 후보 0개 | 호출 없이 `[]` |
| 후보가 `window_size` 이하 | 1 call, 모든 문서가 `finalist=True` |
| 묶음 크기가 다름 | 허용. 최대 1개 차이 |
| `top_k`가 finalist 수보다 큼 | 허용. 탈락 문서가 `finalist=False`로 이어진다 |
| `hand 수 * quota > window_size` | 호출 전에 `RerankInputError`. 메시지에 후보 수, hand 수, 고칠 파라미터를 쓴다 |
| 한 hand의 provider 호출 실패 | `RerankProviderError`. 부분 결과를 반환하지 않는다 |
| 한 hand의 잘못된 ranking | `RerankParseError`. 보정하지 않는다 |
| async에서 한 hand가 실패 | 남은 hand 호출을 취소하고 오류를 올린다. 쓰지 않을 호출의 비용을 줄이기 위해서다 |
| 잘못된 설정값 | `ValueError` |
| 긴 문서 | 호출 전에 `DocumentTooLongError` |

## 6. 테스트 계획 (Test Plan)
모든 테스트는 fake model을 쓴다. live Azure, LM Studio 호출은 하지 않는다.

- **성공 케이스 (Happy Paths)**
  - 후보 100개: hand별 구성이 `0, 5, 10, ...` 형태이고, call 크기가 `[20, 20, 20, 20, 20, 20]`이다.
  - final call의 입력 순서와 탈락 문서의 순서가 `(hand 안 순위, 검색 순위)`다.
  - async: 5개 hand가 모두 시작된 뒤에만 응답하는 fake model로 동시 실행을 증명한다. 직렬이면 테스트가 멈추므로 timeout을 둔다.
  - async: final call은 모든 hand가 끝난 뒤에 시작한다. `hand_parallelism=2`이면 동시 호출이 2를 넘지 않는다.
  - sync와 async의 결과가 같다.
- **엣지/실패 케이스 (Edge & Failure Cases)**
  - 후보 0, 1, 20, 21, 41, 100, 101, 400, 401개
  - 5절 표의 모든 행
- **공통 smoke**: `tests/fixtures/reranking_smoke_fixture.jsonl`과 기존 metric을 재사용한다.
- **CI**: Python 3.10, 3.11, 3.12에서 pytest, ruff, mypy, build

---

## 7. 작업 태스크 추적 (Task Checklist)

### Phase 1: 컨텍스트 및 설계 확인
- [x] 관련 기존 코드베이스 및 Wiki 문서 확인
- [x] Reference 요약 작성
- [x] 사용자 스펙 검토 및 최종 승인

### Phase 2: 로직 구현 (Implementation)
- [x] `src/ranksmith/strategies/dealrank.py`: sync, async Strategy
- [x] export와 `src/ranksmith/azure.py` 연결
- [x] `scripts/compare_reranking.py`: opt-in 비교 대상

### Phase 3: 검증 (Verification)
- [x] `tests/test_dealrank.py`: 6절의 테스트
- [x] 기존 public import, example, fixture 테스트 갱신
- [ ] `./scripts/verify.sh`와 같은 CI 통과

### Phase 4: 완료 및 정리
- [x] README, CHANGELOG, wiki, example, advisor 갱신
- [ ] 본 문서의 상태를 `Completed`로 변경
