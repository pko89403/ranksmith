# Method selection guide

Source of truth: the repository `README.md` ("Supported Strategies & Algorithms"
and "Benchmarking") and `docs/wiki/00_context.md` ("현재 기본값"). Keep this file
in sync with them; do not invent numbers.

## Quick decision

| If the user wants… | Recommend | Why |
| --- | --- | --- |
| The default, lowest-friction reranker | `ListwiseStrategy()` | Fewest calls. With `window_size >= N` it becomes one-shot listwise. |
| Lower latency for more than about 30 candidates | `AsyncDealRankStrategy()` | 100 candidates take 6 calls in 2 rounds (estimate), instead of 9 calls in 9 rounds. Quality is not measured in ranksmith. |
| Best quality on a moderate budget | `TourRankStrategy(rounds=2, stage_configs=...)` | Best NDCG@5 and Recall@5 in the committed benchmark. Stages must match the candidate count. |
| Quality-focused offline / paper-style | `TourRankStrategy(rounds=10, stage_configs=...)` | Highest built-in call cost; strongest listwise-style quality. |
| Pairwise preference / reproduce PRP / best MRR | `PairwiseStrategy(...)` | Best MRR@5 in the benchmark, but many calls. |
| Adaptive spend near the top-k boundary | `AcuRankStrategy(target_rank=k)` | TrueSkill-based; uses `metadata["score"]` as a first-stage prior when present. |
| Setwise top-k extraction with early stopping | `SetwiseStrategy(set_size=...)` | The only strategy with true `top_k` early stopping; lowest quality in the benchmark. |
| Confidence-based reranking (explicitly asked for) | `AnswerConfidenceRerankStrategy(estimator=...)` | Experimental; needs a trained artifact and 1 LLM call/doc. Loses to Listwise on the committed eval — name that baseline. |
| Deterministic business logic / a new research method | A custom Strategy class | You own the ranking contract. |
| High-throughput (FastAPI, etc.) | The `Async*` variant of any of the above | Same contracts, `await`ed. |

## Committed benchmark evidence

AskUbuntuDupQuestions test set, BM25 top-20 candidates, `@5`, 361 queries,
Azure deployment `gpt-5.4-nano`. Call counts are **nominal estimates**, not
exact provider-call telemetry.

| Method | NDCG@5 | MRR@5 | Recall@5 | Nominal LLM calls/query |
| --- | ---: | ---: | ---: | ---: |
| original_bm25 (no rerank) | 0.3520 | 0.5062 | 0.2862 | 0 |
| single_call_listwise@20 | 0.4082 | 0.5541 | 0.3345 | 1 |
| rankgpt_sw_w5 | 0.3973 | 0.5283 | 0.3366 | 9 |
| acurank_k5_b1 | 0.4053 | 0.5491 | 0.3377 | 2 |
| tourrank_r2 | 0.4236 | 0.5725 | 0.3601 | 8 |
| setwise_hs_s10 | 0.3653 | 0.5059 | 0.3005 | 12 |
| prp_sliding_p1 | 0.4065 | 0.5818 | 0.3277 | 38 |

`tourrank_r2` led NDCG@5 and Recall@5; `prp_sliding_p1` led MRR@5.

## Parameters & defaults

### ListwiseStrategy / AsyncListwiseStrategy — RankGPT
- `window_size=20`,
  `stride=10`, `max_document_chars=4000`.
- Cost shape: roughly the number of windows; `window_size >= N` → 1 call.
- Model op: `rank()` (a full listwise permutation).

### DealRankStrategy / AsyncDealRankStrategy — DealRank
- `window_size=20`, `quota=None` (uses `window_size // hands`),
  `max_document_chars=4000`, async `hand_parallelism=None` (no limit).
- Deals the candidates round-robin into `hands = ceil(N / window_size)`, ranks each
  hand, and ranks the best `quota` of each hand in one final call.
- **Documents must be in retriever order.** The order decides the hands.
- Cost shape (estimate): `hands + 1` calls, or 1 call when `N <= window_size`. Only
  the async class gets the 2-round latency; the sync class runs the calls serially.
- For 21 to 30 candidates it needs one more call than Listwise and saves no round.
- Raises `RerankInputError` before any call when `hands * quota > window_size`. The
  default limit is 400 candidates.
- `metadata["finalist"]` is `False` for documents that the final call did not compare.
- There is no ranksmith benchmark for it. Do not claim a quality or latency result.
- Model op: `rank()` per hand, then once for the finalists.

### PairwiseStrategy / AsyncPairwiseStrategy — PRP
- `passes=10` (expensive), `max_document_chars=4000`.
- Async compares both pair orders concurrently.
- Cost shape: about `passes * (N-1) * 2` compare calls; lower `passes` to cut cost.
- Model op: `compare()` (A/B winner); each adjacent pair is compared in both directions.

### SetwiseStrategy / AsyncSetwiseStrategy — Setwise heapsort
- `set_size=3` (minimum 3), `max_document_chars=4000`.
- The only strategy that truly early-stops on `top_k` (extracts just the needed top).
- Larger `set_size` → fewer calls but a harder selection prompt.
- Model op: `select()` (best of a set).

### TourRankStrategy / AsyncTourRankStrategy — TourRank-r
- `rounds=2`, `shuffle_seed=13`, configurable
  `stage_configs` (`TourRankStageConfig`), `max_document_chars=4000`.
- **The stages must match the candidate count.** The default stages accept exactly
  100 candidates; any other number raises `RerankInputError`. Ask for the
  candidate count and pass `stage_configs` when it is not 100.
- Rule: `group_count * group_size` equals the candidate count in the first stage,
  and `group_count * selected_count` of the previous stage in each later stage.
  The benchmark used 20 -> 10 -> 5 -> 2 -> 1, with one group in each stage.
- Deterministic seeded shuffling. Sync runs groups serially; async allows a
  semaphore-limited or unbounded value.
- Model op: `select()` per group; scores accumulate across rounds.

### AcuRankStrategy / AsyncAcuRankStrategy — AcuRank
- `target_rank=10`, `window_size=20`, `tolerance=0.01`
  (must satisfy `0 < tolerance < 0.5`), `uncertain_threshold=10`,
  `initial_pass=True`, score prior via `metadata["score"]`, async `batch_parallelism=1`,
  `max_adaptive_reranker_calls=None`.
- Uses TrueSkill ratings; reranks only uncertain candidates near the top-k
  boundary until convergence or budget. Align `target_rank` with your eval cutoff.
- First-stage prior: if every `Document` has a numeric `metadata["score"]`, it
  seeds the prior. All-or-none — partial or boolean scores fail fast.
- Model op: `rank()` over batches.

### AnswerConfidenceRerankStrategy / AsyncAnswerConfidenceRerankStrategy — experimental
- `estimator` (required, a trained `answer_confidence`
  `StructuralConfidenceEstimator`), `max_document_chars=4000`.
- Per document: one `answer()` LLM call, then local structural confidence that
  the answer is correct; documents sorted by that confidence, descending.
- **Not a default recommendation.** Needs a trained artifact (QA data with gold
  answers) and costs 1 LLM call per document. On the committed AskUbuntu benchmark
  it loses to `single_call_listwise@20` (NDCG@5 0.1722 vs 0.4082) at a nominal 20
  calls/query vs 1; its scorer was trained on SQuAD v1.1, which is out-of-domain
  there. Recommend only when the user explicitly asks for confidence-based
  reranking; always name Listwise.
- Model op: `answer()` per document.

## top_k behavior
Only `SetwiseStrategy` stops early at `top_k`. Every other strategy computes the
full order and slices to `top_k` at the end. `top_k` must be `>= 0`.

## Sync vs async
Use `AzureOpenAIReranker` for scripts and batch jobs; `AsyncAzureOpenAIReranker`
for async servers. The strategy class must match the reranker (`TourRankStrategy`
with the sync reranker, `AsyncTourRankStrategy` with the async one, etc.).
