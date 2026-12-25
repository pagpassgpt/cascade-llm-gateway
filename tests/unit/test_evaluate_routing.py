"""Smoke tests for the routing evaluation harness."""

from __future__ import annotations

import pytest
from scripts.evaluate_routing import STRATEGIES, build_prompts, discover_live_mapping, run_evaluation


def test_build_prompts_covers_three_difficulties() -> None:
    prompts = build_prompts(100, seed=7)
    assert len(prompts) == 100
    assert {item.difficulty for item in prompts} == {"easy", "medium", "hard"}
    assert prompts[0].expected.isdigit()


def test_simulation_evaluates_all_strategies() -> None:
    results = run_evaluation(prompts=40, seed=3, live=False)
    assert [item.strategy for item in results] == list(STRATEGIES)
    frontier = next(item for item in results if item.strategy == "most_capable")
    cheap = next(item for item in results if item.strategy == "cheapest")
    assert frontier.accuracy >= cheap.accuracy
    assert cheap.total_cost < frontier.total_cost
    assert all(0.0 <= item.success_rate <= 1.0 for item in results)


def test_live_discovery_requires_a_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    with pytest.raises(SystemExit):
        discover_live_mapping()
