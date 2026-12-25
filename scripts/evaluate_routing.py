#!/usr/bin/env python3
"""Reproducible 1,000-prompt routing evaluation across three model tiers.

Default mode is a calibrated multi-tier simulation with a mid-run provider
degradation shock. Pass --live to replay the same prompt set against real
OpenAI, Anthropic, Gemini, or local Ollama endpoints when they are configured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from cascade.routing.bandit import BanditRouter
from cascade.settings import BanditConfig, RouteConfig, RouteTarget

ROOT = Path(__file__).resolve().parents[1]

ASSET_DIR = ROOT / "docs" / "assets"
STRATEGIES = (
    "most_capable",
    "cheapest",
    "random",
    "cost_aware",
    "thompson_sampling",
    "ucb1",
)
TIERS = ("frontier", "balanced", "fast-cheap")
Difficulty = Literal["easy", "medium", "hard"]

# Transparent calibrated profiles. These are simulation parameters, not live measurements.
TIER_PROFILES: dict[str, dict[str, Any]] = {
    "frontier": {
        "cost_usd": 0.0120,
        "cost_weight": 1.8,
        "latency_ms": {"easy": 380.0, "medium": 640.0, "hard": 910.0},
        "accuracy": {"easy": 0.98, "medium": 0.94, "hard": 0.88},
    },
    "balanced": {
        "cost_usd": 0.0030,
        "cost_weight": 0.7,
        "latency_ms": {"easy": 220.0, "medium": 360.0, "hard": 540.0},
        "accuracy": {"easy": 0.95, "medium": 0.86, "hard": 0.70},
    },
    "fast-cheap": {
        "cost_usd": 0.0004,
        "cost_weight": 0.15,
        "latency_ms": {"easy": 90.0, "medium": 140.0, "hard": 210.0},
        "accuracy": {"easy": 0.90, "medium": 0.71, "hard": 0.46},
    },
}

SHOCK_START = 500
SHOCK_END = 650
SHOCK_TIER = "balanced"


@dataclass(frozen=True)
class PromptCase:
    prompt_id: int
    difficulty: Difficulty
    text: str
    expected: str


@dataclass
class AttemptResult:
    tier: str
    ok: bool
    correct: bool
    latency_ms: float
    cost_usd: float
    answer: str
    error: str | None = None


@dataclass
class StrategyResult:
    strategy: str
    accuracy: float
    total_cost: float
    p95_latency_ms: float
    success_rate: float
    cost_savings_vs_frontier: float
    correct: int
    successes: int
    prompts: int
    latencies: list[float] = field(default_factory=list)


def _unit_interval(*parts: object) -> float:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def build_prompts(count: int, seed: int) -> list[PromptCase]:
    rng = random.Random(seed)
    difficulties: list[Difficulty] = (["easy"] * 40 + ["medium"] * 35 + ["hard"] * 25) * ((count // 100) + 1)
    prompts: list[PromptCase] = []
    for index in range(count):
        difficulty = difficulties[index]
        if difficulty == "easy":
            left = rng.randint(2, 20)
            right = rng.randint(2, 20)
            text = f"Return only the integer sum of {left} and {right}."
            expected = str(left + right)
        elif difficulty == "medium":
            width = rng.randint(3, 12)
            height = rng.randint(3, 12)
            text = f"A rectangle is {width} by {height}. Return only its area as an integer."
            expected = str(width * height)
        else:
            start = rng.randint(3, 9)
            text = f"Start with {start}, multiply by 3, add 7, then subtract 2. Return only the final integer."
            expected = str(start * 3 + 7 - 2)
        prompts.append(PromptCase(prompt_id=index, difficulty=difficulty, text=text, expected=expected))
    return prompts


def in_shock(prompt_id: int, n_prompts: int) -> bool:
    if n_prompts < 20:
        start = max(1, n_prompts // 2)
        end = min(n_prompts, start + max(3, n_prompts // 5))
        return start <= prompt_id < end
    scale = n_prompts / 1000.0
    return int(SHOCK_START * scale) <= prompt_id < int(SHOCK_END * scale)


class SimulatedFleet:
    def __init__(self, seed: int, n_prompts: int) -> None:
        self.seed = seed
        self.n_prompts = n_prompts

    def complete(self, prompt: PromptCase, tier: str) -> AttemptResult:
        profile = TIER_PROFILES[tier]
        shock = in_shock(prompt.prompt_id, self.n_prompts) and tier == SHOCK_TIER
        latency = float(profile["latency_ms"][prompt.difficulty])
        latency *= 0.92 + 0.16 * _unit_interval(self.seed, prompt.prompt_id, tier, "lat")
        cost = float(profile["cost_usd"])
        if shock:
            latency *= 4.5
            if _unit_interval(self.seed, prompt.prompt_id, tier, "429") < 0.55:
                return AttemptResult(tier, False, False, latency, cost * 0.1, "", "429")
        accuracy = float(profile["accuracy"][prompt.difficulty])
        correct = _unit_interval(self.seed, prompt.prompt_id, tier, "acc") < accuracy
        answer = prompt.expected if correct else f"wrong-{prompt.expected}"
        return AttemptResult(tier, True, correct, latency, cost, answer)


class LiveFleet:
    def __init__(self, mapping: dict[str, dict[str, str]]) -> None:
        self.mapping = mapping

    def complete(self, prompt: PromptCase, tier: str) -> AttemptResult:
        spec = self.mapping[tier]
        started = time.perf_counter()
        try:
            answer = _live_complete(spec, prompt.text)
            latency = (time.perf_counter() - started) * 1000
            correct = prompt.expected in answer.replace(",", "")
            return AttemptResult(tier, True, correct, latency, float(spec["cost_usd"]), answer)
        except Exception as exc:
            latency = (time.perf_counter() - started) * 1000
            return AttemptResult(tier, False, False, latency, float(spec["cost_usd"]) * 0.1, "", str(exc))


def _http_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float = 60.0) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body[:240]}") from exc


def _live_complete(spec: dict[str, str], prompt: str) -> str:
    kind = spec["kind"]
    model = spec["model"]
    system = "Answer with the final integer only."
    if kind in {"openai", "openai_compat", "ollama"}:
        headers = {}
        if spec.get("api_key"):
            headers["Authorization"] = f"Bearer {spec['api_key']}"
        payload = {
            "model": model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        data = _http_json(spec["url"], payload, headers)
        return str(data["choices"][0]["message"]["content"])
    if kind == "anthropic":
        payload = {
            "model": model,
            "max_tokens": 64,
            "temperature": 0,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        data = _http_json(
            spec["url"],
            payload,
            {"x-api-key": spec["api_key"], "anthropic-version": "2023-06-01"},
        )
        blocks = data.get("content") or []
        return "".join(str(block.get("text", "")) for block in blocks if isinstance(block, dict))
    if kind == "gemini":
        url = f"{spec['url']}?key={spec['api_key']}"
        payload = {"contents": [{"parts": [{"text": f"{system}\n{prompt}"}]}]}
        data = _http_json(url, payload, {})
        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [{}]
        return str(parts[0].get("text", ""))
    raise RuntimeError(f"unsupported live provider kind {kind}")


def _ollama_models(base_url: str) -> list[str]:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=1.5) as response:
            payload = json.loads(response.read().decode())
    except Exception:
        return []
    models = []
    for item in payload.get("models") or []:
        name = item.get("name")
        if isinstance(name, str):
            models.append(name)
    return models


def discover_live_mapping() -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {}
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    ollama_url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    ollama_models = _ollama_models(ollama_url)

    if openai_key:
        mapping["frontier"] = {
            "kind": "openai",
            "model": os.environ.get("CASCADE_EVAL_FRONTIER_MODEL", "gpt-4o"),
            "url": "https://api.openai.com/v1/chat/completions",
            "api_key": openai_key,
            "cost_usd": "0.0120",
        }
        mapping.setdefault(
            "balanced",
            {
                "kind": "openai",
                "model": os.environ.get("CASCADE_EVAL_BALANCED_MODEL", "gpt-4o-mini"),
                "url": "https://api.openai.com/v1/chat/completions",
                "api_key": openai_key,
                "cost_usd": "0.0030",
            },
        )
    if anthropic_key:
        mapping.setdefault(
            "frontier",
            {
                "kind": "anthropic",
                "model": os.environ.get("CASCADE_EVAL_FRONTIER_MODEL", "claude-3-5-sonnet-latest"),
                "url": "https://api.anthropic.com/v1/messages",
                "api_key": anthropic_key,
                "cost_usd": "0.0120",
            },
        )
        mapping.setdefault(
            "balanced",
            {
                "kind": "anthropic",
                "model": os.environ.get("CASCADE_EVAL_BALANCED_MODEL", "claude-3-5-haiku-latest"),
                "url": "https://api.anthropic.com/v1/messages",
                "api_key": anthropic_key,
                "cost_usd": "0.0030",
            },
        )
    if gemini_key:
        mapping.setdefault(
            "fast-cheap",
            {
                "kind": "gemini",
                "model": os.environ.get("CASCADE_EVAL_CHEAP_MODEL", "gemini-2.0-flash"),
                "url": "https://generativelanguage.googleapis.com/v1beta/models/"
                + os.environ.get("CASCADE_EVAL_CHEAP_MODEL", "gemini-2.0-flash")
                + ":generateContent",
                "api_key": gemini_key,
                "cost_usd": "0.0004",
            },
        )
        mapping.setdefault(
            "balanced",
            {
                "kind": "gemini",
                "model": "gemini-2.0-flash",
                "url": "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
                "api_key": gemini_key,
                "cost_usd": "0.0030",
            },
        )
    if ollama_models:
        chosen = ollama_models[0]
        cheap = ollama_models[-1]
        mapping.setdefault(
            "frontier",
            {
                "kind": "ollama",
                "model": chosen,
                "url": f"{ollama_url.rstrip('/')}/v1/chat/completions",
                "api_key": "",
                "cost_usd": "0.0",
            },
        )
        mapping.setdefault(
            "balanced",
            {
                "kind": "ollama",
                "model": chosen,
                "url": f"{ollama_url.rstrip('/')}/v1/chat/completions",
                "api_key": "",
                "cost_usd": "0.0",
            },
        )
        mapping.setdefault(
            "fast-cheap",
            {
                "kind": "ollama",
                "model": cheap,
                "url": f"{ollama_url.rstrip('/')}/v1/chat/completions",
                "api_key": "",
                "cost_usd": "0.0",
            },
        )
    missing = [tier for tier in TIERS if tier not in mapping]
    if missing:
        raise SystemExit(
            "live mode needs OpenAI, Anthropic, Gemini, or Ollama coverage for every tier; "
            f"missing {', '.join(missing)}. Set API keys or start Ollama, or run without --live."
        )
    return mapping


def _targets() -> list[RouteTarget]:
    return [
        RouteTarget(provider=tier, model=tier, cost_weight=float(TIER_PROFILES[tier]["cost_weight"])) for tier in TIERS
    ]


def _route(algorithm: str) -> RouteConfig:
    return RouteConfig(
        alias="eval",
        strategy="bandit",
        bandit_algorithm=algorithm,  # type: ignore[arg-type]
        bandit_epsilon=0.0,
        targets=_targets(),
    )


def choose_tier(
    strategy: str,
    prompt: PromptCase,
    *,
    rng: random.Random,
    bandit: BanditRouter | None,
) -> str:
    if strategy == "most_capable":
        return "frontier"
    if strategy == "cheapest":
        return "fast-cheap"
    if strategy == "random":
        return rng.choice(list(TIERS))
    if strategy == "cost_aware":
        if prompt.difficulty == "easy":
            return "fast-cheap"
        if prompt.difficulty == "medium":
            return "balanced"
        return "frontier"
    if bandit is None:
        raise RuntimeError("bandit strategy requires a router")
    algorithm = "thompson" if strategy == "thompson_sampling" else "ucb1"
    ordered = bandit.order(_route(algorithm))
    return ordered[0].provider


def fallback_order(strategy: str, primary: str, bandit: BanditRouter | None) -> list[str]:
    if strategy in {"thompson_sampling", "ucb1"} and bandit is not None:
        algorithm = "thompson" if strategy == "thompson_sampling" else "ucb1"
        return [target.provider for target in bandit.order(_route(algorithm))]
    remaining = [tier for tier in ("fast-cheap", "balanced", "frontier") if tier != primary]
    if strategy == "most_capable":
        return [primary]
    if strategy == "cheapest":
        return [primary, "balanced", "frontier"]
    return [primary, *remaining]


def evaluate_strategy(
    strategy: str,
    prompts: list[PromptCase],
    fleet: SimulatedFleet | LiveFleet,
    *,
    seed: int,
) -> StrategyResult:
    rng = random.Random(seed + STRATEGIES.index(strategy) * 17)
    bandit = None
    if strategy in {"thompson_sampling", "ucb1"}:
        algorithm = "thompson" if strategy == "thompson_sampling" else "ucb1"
        bandit = BanditRouter(
            BanditConfig(algorithm=algorithm, epsilon=0.0, explore_unseen=True, decay=0.98),
            rng=random.Random(seed + 99),
        )
    correct = 0
    successes = 0
    total_cost = 0.0
    latencies: list[float] = []
    for prompt in prompts:
        primary = choose_tier(strategy, prompt, rng=rng, bandit=bandit)
        chain = fallback_order(strategy, primary, bandit)
        prompt_latency = 0.0
        prompt_cost = 0.0
        answered = False
        prompt_correct = False
        for tier in chain:
            result = fleet.complete(prompt, tier)
            prompt_latency += result.latency_ms
            prompt_cost += result.cost_usd
            target = RouteTarget(
                provider=tier,
                model=tier,
                cost_weight=float(TIER_PROFILES[tier]["cost_weight"]),
            )
            if bandit is not None:
                quality = 1.0 if result.correct else 0.0
                bandit.observe(
                    target,
                    success=result.ok,
                    latency_ms=result.latency_ms,
                    cost_weight=target.cost_weight,
                    quality=quality,
                )
            if result.ok:
                answered = True
                prompt_correct = result.correct
                break
        latencies.append(prompt_latency)
        total_cost += prompt_cost
        if answered:
            successes += 1
        if prompt_correct:
            correct += 1
    n = max(1, len(prompts))
    p95 = sorted(latencies)[min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1))]
    return StrategyResult(
        strategy=strategy,
        accuracy=correct / n,
        total_cost=total_cost,
        p95_latency_ms=p95,
        success_rate=successes / n,
        cost_savings_vs_frontier=0.0,
        correct=correct,
        successes=successes,
        prompts=len(prompts),
        latencies=latencies,
    )


def apply_savings(results: list[StrategyResult]) -> None:
    frontier = next(item for item in results if item.strategy == "most_capable")
    baseline = frontier.total_cost or 1.0
    for item in results:
        item.cost_savings_vs_frontier = (baseline - item.total_cost) / baseline


def render_table(results: list[StrategyResult]) -> str:
    header = (
        "| Strategy | Accuracy | Total Cost | P95 Latency | Success Rate | Cost Savings vs Frontier |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = [header]
    for item in results:
        rows.append(
            f"| {item.strategy} | {item.accuracy:.1%} | ${item.total_cost:.4f} | "
            f"{item.p95_latency_ms:.1f} ms | {item.success_rate:.1%} | {item.cost_savings_vs_frontier:.1%} |"
        )
    return "\n".join(rows)


def render_svg(results: list[StrategyResult], path: Path) -> None:
    width, height = 920, 420
    margin_left, margin_bottom, margin_top = 70, 90, 40
    chart_w = width - margin_left - 30
    chart_h = height - margin_top - margin_bottom
    metrics = [
        ("Accuracy", [item.accuracy for item in results], "#7c9cff"),
        ("Success", [item.success_rate for item in results], "#3dd68c"),
        ("Savings", [max(0.0, item.cost_savings_vs_frontier) for item in results], "#f5c451"),
    ]
    group_w = chart_w / len(results)
    bar_w = group_w / 4
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0b0d12"/>',
        '<text x="24" y="26" fill="#e8edf7" font-family="Segoe UI, sans-serif" font-size="18">'
        "Routing strategy comparison</text>",
    ]
    for tick in range(0, 6):
        y = margin_top + chart_h - (tick / 5) * chart_h
        parts.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{width - 20}" y2="{y:.1f}" stroke="#242b3d"/>')
        parts.append(
            f'<text x="18" y="{y + 4:.1f}" fill="#93a0b8" font-size="11" font-family="Segoe UI, sans-serif">'
            f"{tick * 20}%</text>"
        )
    for index, item in enumerate(results):
        x0 = margin_left + index * group_w
        for metric_index, (_label, values, color) in enumerate(metrics):
            value = max(0.0, min(1.0, values[index]))
            bar_h = value * chart_h
            x = x0 + 10 + metric_index * bar_w
            y = margin_top + chart_h - bar_h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 4:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
        parts.append(
            f'<text x="{x0 + group_w / 2:.1f}" y="{height - 48}" fill="#e8edf7" font-size="11" '
            f'text-anchor="middle" font-family="Segoe UI, sans-serif">{item.strategy}</text>'
        )
    legend_x = 70
    for label, _values, color in metrics:
        parts.append(f'<rect x="{legend_x}" y="{height - 28}" width="12" height="12" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 16}" y="{height - 18}" fill="#93a0b8" font-size="12" '
            f'font-family="Segoe UI, sans-serif">{label}</text>'
        )
        legend_x += 110
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def render_png(results: list[StrategyResult], path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    labels = [item.strategy for item in results]
    accuracy = [item.accuracy for item in results]
    success = [item.success_rate for item in results]
    savings = [item.cost_savings_vs_frontier for item in results]
    x = list(range(len(labels)))
    width = 0.25
    fig, axis = plt.subplots(figsize=(11.2, 4.8))
    axis.bar([i - width for i in x], accuracy, width, label="Accuracy", color="#7c9cff")
    axis.bar(x, success, width, label="Success rate", color="#3dd68c")
    axis.bar([i + width for i in x], savings, width, label="Cost savings vs frontier", color="#f5c451")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=15, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Rate")
    axis.set_title("Cascade routing strategies on the 1,000-prompt evaluation")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def write_assets(results: list[StrategyResult]) -> dict[str, str]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = ASSET_DIR / "routing-evaluation.svg"
    png_path = ASSET_DIR / "routing-evaluation.png"
    json_path = ASSET_DIR / "routing-evaluation.json"
    render_svg(results, svg_path)
    wrote_png = render_png(results, png_path)
    payload = {
        "strategies": [
            {
                "strategy": item.strategy,
                "accuracy": item.accuracy,
                "total_cost": item.total_cost,
                "p95_latency_ms": item.p95_latency_ms,
                "success_rate": item.success_rate,
                "cost_savings_vs_frontier": item.cost_savings_vs_frontier,
                "correct": item.correct,
                "successes": item.successes,
                "prompts": item.prompts,
            }
            for item in results
        ]
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    written = {"svg": str(svg_path), "json": str(json_path)}
    if wrote_png:
        written["png"] = str(png_path)
    return written


def run_evaluation(*, prompts: int, seed: int, live: bool) -> list[StrategyResult]:
    cases = build_prompts(prompts, seed)
    fleet: SimulatedFleet | LiveFleet
    fleet = LiveFleet(discover_live_mapping()) if live else SimulatedFleet(seed, prompts)
    results = [evaluate_strategy(strategy, cases, fleet, seed=seed) for strategy in STRATEGIES]
    apply_savings(results)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-assets", action="store_true")
    args = parser.parse_args(argv)
    results = run_evaluation(prompts=max(1, args.prompts), seed=args.seed, live=args.live)
    mode = "live" if args.live else "calibrated-simulation"
    print(f"mode={mode} prompts={args.prompts} seed={args.seed}")
    print(render_table(results))
    if not args.no_assets:
        written = write_assets(results)
        print("assets=" + json.dumps(written))
    means = {item.strategy: statistics.mean(item.latencies) for item in results}
    print("mean_latency_ms=" + json.dumps({key: round(value, 2) for key, value in means.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
