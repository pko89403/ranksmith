from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ranksmith.model import _build_selection_prompt
from ranksmith.types import Document

ROOT = Path(__file__).resolve().parents[1]


def test_pairwise_prp_example_runs_without_live_provider() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "pairwise_prp.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Pairwise PRP-Sliding-K example" in result.stdout
    assert "rank=01 id=vitamin_c" in result.stdout
    assert "rank=02 id=vitamin_b12" in result.stdout
    assert "compare_calls=18" in result.stdout


def test_custom_strategy_example_runs_without_live_provider() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "custom_strategy.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Custom Strategy example" in result.stdout
    assert "length_strategy rank=01 id=vitamin_c" in result.stdout
    assert "model_client_strategy rank=01 id=vitamin_b12" in result.stdout
    assert "model_client_error=provider timeout" in result.stdout


def test_tourrank_example_runs_without_live_provider() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "tourrank.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "TourRank-r example" in result.stdout
    assert "tourrank rank=01 id=vitamin_c" in result.stdout
    assert "tourrank rank=02 id=vitamin_b12" in result.stdout
    assert "select_calls=4" in result.stdout


def test_dealrank_example_runs_without_live_provider() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "dealrank.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "DealRank example" in result.stdout
    assert "dealrank rank=01 id=doc_007 finalist=True" in result.stdout
    assert "dealrank rank=02 id=doc_042 finalist=True" in result.stdout
    assert "dealrank rank=03 id=doc_099 finalist=True" in result.stdout
    assert "rank_calls=6" in result.stdout
    assert "max_concurrent_calls=5" in result.stdout


def test_setwise_heapsort_example_runs_without_live_provider() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "setwise_heapsort.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Setwise Heapsort example" in result.stdout
    assert "rank=01 id=vitamin_c" in result.stdout
    assert "rank=02 id=vitamin_b12" in result.stdout
    assert "select_calls=" in result.stdout


def test_answer_confidence_example_runs_without_live_provider() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "answer_confidence.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Answer Confidence rerank example" in result.stdout
    assert "rank=01 id=vitamin_c answer_confidence=0.90" in result.stdout
    assert "rank=02 id=vitamin_b12 answer_confidence=0.80" in result.stdout
    assert "answer_calls=4" in result.stdout


def test_selection_prompt_example_matches_top_m() -> None:
    prompt = _build_selection_prompt(
        "query",
        [Document(text=f"doc {index}") for index in range(10)],
        top_m=4,
    )

    assert '{"selected": [1, 2, 3, 4]}' in prompt
    assert "Return exactly 4 candidate numbers" in prompt
