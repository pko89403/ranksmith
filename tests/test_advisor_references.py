from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import pytest

import ranksmith

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / "skills" / "ranksmith-advisor"

_EXAMPLE_RE = re.compile(r"examples/[\w./-]+\.py")
_IMPORT_RE = re.compile(r"from ranksmith import\s+(?:\(([^)]*)\)|([^\n]+))")
_INLINE_STRATEGY_RE = re.compile(r"`(\w+Strategy\([^`]*\))`")
_PYTHON_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _skill_markdown_files() -> list[Path]:
    files = sorted(SKILL_DIR.glob("*.md"))
    assert files, f"no skill markdown found in {SKILL_DIR}"
    return files


def _imported_names(body: str) -> list[str]:
    # Strip inline comments per line before splitting on commas, so a symbol
    # after an inline comment in a multi-line import is still validated.
    no_comments = "\n".join(line.split("#")[0] for line in body.splitlines())
    names: list[str] = []
    for raw in no_comments.split(","):
        name = raw.strip().split(" as ")[0].strip()
        if name:
            names.append(name)
    return names


def test_referenced_examples_exist() -> None:
    missing: list[str] = []
    for path in _skill_markdown_files():
        text = path.read_text(encoding="utf-8")
        for rel in sorted(set(_EXAMPLE_RE.findall(text))):
            if not (ROOT / rel).is_file():
                missing.append(f"{path.name}: {rel}")
    assert not missing, f"referenced example files do not exist: {missing}"


def test_snippets_use_public_ranksmith_symbols() -> None:
    public = set(ranksmith.__all__)
    unknown: list[str] = []
    for path in _skill_markdown_files():
        text = path.read_text(encoding="utf-8")
        for paren_body, line_body in _IMPORT_RE.findall(text):
            for name in _imported_names(paren_body or line_body):
                if name not in public:
                    unknown.append(f"{path.name}: {name}")
    assert not unknown, f"snippets import non-public ranksmith symbols: {unknown}"


# Defaults the advisor docs (method-guide.md) tell the model to rely on. If a
# default changes in src/ranksmith, this guard fails so the advisor docs are
# updated in lock-step instead of silently drifting.
_DOCUMENTED_DEFAULTS: dict[str, dict[str, object]] = {
    "ListwiseStrategy": {
        "window_size": 20,
        "stride": 10,
        "max_document_chars": 4000,
    },
    "DealRankStrategy": {
        "window_size": 20,
        "quota": None,
        "max_document_chars": 4000,
    },
    "AsyncDealRankStrategy": {
        "hand_parallelism": None,
    },
    "PairwiseStrategy": {
        "passes": 10,
        "max_document_chars": 4000,
    },
    "SetwiseStrategy": {
        "set_size": 3,
        "max_document_chars": 4000,
    },
    "TourRankStrategy": {
        "rounds": 2,
        "shuffle_seed": 13,
        "max_document_chars": 4000,
    },
    "AcuRankStrategy": {
        "target_rank": 10,
        "window_size": 20,
        "tolerance": 0.01,
        "uncertain_threshold": 10,
        "initial_pass": True,
        "max_adaptive_reranker_calls": None,
    },
    "AnswerConfidenceRerankStrategy": {
        "max_document_chars": 4000,
    },
}


def test_documented_strategy_defaults_match_source() -> None:
    mismatches: list[str] = []
    for cls_name, expected in _DOCUMENTED_DEFAULTS.items():
        cls = getattr(ranksmith, cls_name)
        params = inspect.signature(cls.__init__).parameters
        for param, want in expected.items():
            if param not in params:
                mismatches.append(f"{cls_name}.{param}: param missing from source")
                continue
            got = params[param].default
            if type(got) is not type(want) or got != want:
                mismatches.append(
                    f"{cls_name}.{param}: source default {got!r} != documented {want!r}"
                )
    assert not mismatches, (
        "method-guide.md documents strategy defaults that no longer match source; "
        f"update the advisor docs and this guard together: {mismatches}"
    )


def test_inline_strategy_calls_construct() -> None:
    namespace = {**vars(ranksmith), "k": 5}
    checked = 0
    for path in _skill_markdown_files():
        for call in _INLINE_STRATEGY_RE.findall(path.read_text(encoding="utf-8")):
            if "..." in call:  # The reader must fill in this argument.
                continue
            eval(call, dict(namespace))
            checked += 1
    assert checked, "no inline strategy calls found; update _INLINE_STRATEGY_RE"


class _SelectFirstProvider:
    def complete(self, request: ranksmith.ModelRequest) -> ranksmith.ModelResponse:
        match = re.search(r"exactly (\d+)", request.messages[-1].content)
        assert match is not None
        selected = list(range(1, int(match.group(1)) + 1))
        return ranksmith.ModelResponse(content=json.dumps({"selected": selected}))


@pytest.mark.parametrize(
    "doc",
    ["README.md", "README.ko.md", "skills/ranksmith-advisor/snippets.md"],
)
def test_tourrank_doc_examples_rerank_20_candidates(doc: str) -> None:
    text = (ROOT / doc).read_text(encoding="utf-8")
    blocks = [b for b in _PYTHON_BLOCK_RE.findall(text) if "TourRankStrategy(" in b]
    assert blocks, f"no TourRank example found in {doc}"

    client = ranksmith.ModelClient(provider=_SelectFirstProvider())
    namespace: dict[str, object] = {}
    for block in blocks:
        # Later README blocks reuse names that the first block defines.
        exec(block, namespace)
        reranker = namespace["reranker"]
        assert isinstance(reranker, ranksmith.AzureOpenAIReranker)
        results = ranksmith.AzureOpenAIReranker(
            model_client=client,
            strategy=reranker._strategy,
        ).rerank("query", [f"document {i}" for i in range(20)])
        assert len(results) == 20
