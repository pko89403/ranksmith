# ranksmith 작업 컨텍스트

## 제품 철학
ranksmith는 closed LLM API를 사용해 training-free reranking을 지원하는 작고 신뢰성 있는 Python 패키지다.

핵심 대상은 ChatGPT, Claude, Gemini, Azure OpenAI 같은 hosted LLM이다.
SFT, RL, distillation, logits, attention, hidden states 접근을 전제하지 않는다.

Training 기반 논문도 그대로 재현하지 않는다.
closed API와 training-free 조건에서 실행 가능한 insight만 Strategy, Wrapper, Validator 설계로 번역한다.

## 목표
LLM 기반 reranking을 위한 작고 신뢰성 있는 Python 패키지를 만든다.

## 현재 범위
- Azure OpenAI provider만 실제 호출을 지원한다.
- OpenAI, Anthropic, Gemini provider는 향후 구현을 위한 public stub만 제공한다.
- Zero-shot listwise, 병렬 listwise(DealRank), pairwise PRP, setwise heapsort, tournament, uncertainty-aware adaptive reranking을 지원한다.
- `rankgpt_sliding_window`, `dealrank`, `prp_sliding_k`, `setwise_heapsort`, `tourrank_r`, `acurank` algorithm을 지원한다.
- indexing은 하지 않는다.
- vector search는 하지 않는다.
- LangChain/LlamaIndex adapter는 아직 만들지 않는다.

## 절대 규칙
- Fast fail.
- 문서를 조용히 자르지 않는다.
- 잘못된 ranking을 조용히 보정하지 않는다.
- 부족한 reference를 근거로 algorithm 세부사항을 추론하지 않는다.
- 사용자 승인 없이 public API를 확장하지 않는다.

## Public API
- `AzureOpenAIReranker`
- `AsyncAzureOpenAIReranker`
- `AzureAOAIProvider`
- `AsyncAzureAOAIProvider`
- `ModelClient`
- `AsyncModelClient`
- `ModelProvider`
- `AsyncModelProvider`
- `ModelMessage`
- `ModelRequest`
- `ModelResponse`
- `Document`
- `RerankResult`
- `ListwiseStrategy`
- `AsyncListwiseStrategy`
- `DealRankStrategy`
- `AsyncDealRankStrategy`
- `PairwiseStrategy`
- `AsyncPairwiseStrategy`
- `SetwiseStrategy`
- `AsyncSetwiseStrategy`
- `TourRankStrategy`
- `AsyncTourRankStrategy`
- `TourRankStageConfig`
- `AcuRankStrategy`
- `AsyncAcuRankStrategy`
- `AnswerConfidenceRerankStrategy` (experimental)
- `AsyncAnswerConfidenceRerankStrategy` (experimental)
- `RerankError`
- `RerankInputError`
- `RerankParseError`
- `RerankProviderError`
- `RerankStrategyError`
- `DocumentTooLongError`
- `RerankUsage`
- `parse_ranking_response`
- `parse_selection_response`

## 현재 기본값
- Python `3.10+`
- Package/import name: `ranksmith`
- Build: `uv + hatchling`
- License: MIT
- `rank`: 1-based
- `original_index`: 0-based
- `ListwiseStrategy.algorithm`: `rankgpt_sliding_window`
- `window_size`: `20`
- `stride`: `10`
- `max_document_chars`: `4000`
- `DealRankStrategy.algorithm`: `dealrank`
- `window_size`: `20`
- `quota`: `None` (`window_size // hand 수`)
- `hand_parallelism`: `None` (async 전용, 제한 없음)
- `PairwiseStrategy.algorithm`: `prp_sliding_k`
- `passes`: `10`
- `SetwiseStrategy.algorithm`: `setwise_heapsort`
- `set_size`: `3`
- `TourRankStrategy.algorithm`: `tourrank_r`
- `rounds`: `2`
- `AcuRankStrategy.algorithm`: `acurank`
- `target_rank`: `10`
- `window_size`: `20`
- `tolerance`: `0.01`
- `uncertain_threshold`: `10`
- `initial_pass`: `True`
- score prior metadata key: `score` (고정)

## Codex 읽기 순서
1. `docs/wiki/00_context.md`
2. `docs/wiki/01_decisions.md`
3. `docs/wiki/02_architecture.md`
4. `docs/wiki/03_reference_processing.md`
5. `docs/wiki/04_references_index.md`
6. `docs/wiki/06_verification_policy.md`
7. 관련 reference summary
8. source code
