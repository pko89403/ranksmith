# 결정 기록

## D001 Package 이름
Decision: `ranksmith`

Status: superseded by D011

Reason: 기억하기 쉽고 ranking과 관련 있으며, 프로젝트 시작 시점에 사용 가능했다.

## D002 주요 사용자 경험
Decision: class-first API through `AzureOpenAIReranker`.

Status: accepted

Reason: provider 설정과 reranking 실행이 분리되어 명확하다.

## D003 문서 입력
Decision: accept `Sequence[str | Document]`.

Status: accepted

Reason: 문자열은 첫 사용을 쉽게 만들고, `Document`는 `id`와 `metadata`를 보존한다.

## D004 결과 계약
Decision: `RerankResult(document, rank, original_index, metadata)`.

Status: accepted

Reason: score를 강제하지 않으면서 향후 listwise, pointwise, pairwise 전략을 모두 수용한다.

## D005 Error 정책
Decision: fast fail.

Status: accepted

Reason: reranking 품질이 조용히 왜곡되면 안 된다.

## D006 Strategy 모델
Decision: separate strategy from algorithm.

Status: accepted

Reason: 향후 pointwise, pairwise, tournament, bayesian, confidence algorithm을 수용한다.

## D007 Reference 통제
Decision: if references are insufficient, stop and ask the user.

Status: accepted

Reason: 사용자가 scope, 조사 출처, 구현 방향을 통제한다.

## D008 Pairwise PRP public API
Decision: add `PairwiseStrategy` and `AsyncPairwiseStrategy`.

Status: accepted

Reason: PRP는 listwise permutation이 아니라 pairwise comparison을 비교 단위로 사용하므로, `ListwiseStrategy`에 억지로 넣으면 provider 계약과 알고리즘 의미가 흐려진다.

## D009 Pairwise comparison semantics
Decision: keep listwise `rank()` semantics and add pairwise `compare()` semantics.

Status: superseded by D011

Reason: 기존 JSON permutation 계약을 유지하면서 PRP의 binary choice prompt와 strict winner parsing을 분리한다. 현재 구조에서는 이 도메인 계약을 `ModelClient`가 소유한다.

## D010 TourRank selection semantics
Decision: add selection `select()` semantics and implement TourRank as a separate Strategy.

Status: superseded by D011

Reason: TourRank는 전체 permutation이나 pairwise winner가 아니라 group 안의 top-m selected indexes를 필요로 하므로, 기존 listwise/pairwise 계약에 끼워 넣으면 비교 단위와 오류 정책이 흐려진다. 현재 구조에서는 이 도메인 계약을 `ModelClient`가 소유한다.

## D011 ModelClient / ModelProvider 경계
Decision: replace the old `LLMProvider` family with `ModelClient` and `ModelProvider`.

Status: accepted

Reason: Strategy는 ranksmith 도메인 메서드(`rank`, `compare`, `select`)만 알아야 하고, vendor별 SDK 호출 차이는 `ModelProvider.complete()` adapter에 격리해야 한다.

## D012 Project philosophy
Decision: ranksmith targets training-free reranking over closed LLM APIs.

Status: accepted

Reason: closed API 사용자는 모델 내부 신호나 학습 파이프라인 없이도 안정적인 reranking 모듈을 필요로 한다. Training 기반 논문은 구현 대상이 아니라, 실행 시점에 적용 가능한 insight만 선별해 반영한다.

## D013 DealRank finalist 초과 정책
Decision: add `DealRankStrategy` and `AsyncDealRankStrategy`; fail before any call when `hand 수 * quota > window_size`.

Status: accepted

Reason: 공식 구현은 초과한 finalist를 LLM 비교 없이 뺀다. ranksmith는 숨은 truncation을 금지하므로 `RerankInputError`로 실패한다. `quota` 기본값은 `window_size // hand 수`라서 기본 설정에서는 후보 400개까지 이 오류가 나지 않는다.
