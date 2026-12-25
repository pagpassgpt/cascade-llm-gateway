# Routing evaluation

This document describes the 1,000-prompt routing harness in `scripts/evaluate_routing.py`. The default run is a **calibrated multi-tier simulation**. It is not a live-provider measurement. Pass `--live` to replay the same prompt set against real OpenAI, Anthropic, Gemini, or local Ollama endpoints when those backends are configured.

## What is being compared

Each prompt is answered by one of three tiers:

| Tier | Role in the harness |
| --- | --- |
| `frontier` | Highest calibrated accuracy, highest cost and latency |
| `balanced` | Mid cost and latency; shocked mid-run |
| `fast-cheap` | Lowest cost and latency, weakest hard-prompt accuracy |

Six strategies choose the first tier:

1. `most_capable` always starts with `frontier`
2. `cheapest` always starts with `fast-cheap`
3. `random` samples a tier uniformly
4. `cost_aware` uses the harness difficulty label: easy → `fast-cheap`, medium → `balanced`, hard → `frontier`
5. `thompson_sampling` uses Cascade's quality-aware discounted Thompson sampler
6. `ucb1` uses Cascade's quality-aware UCB1 router

If the chosen tier returns a simulated `429` or a live error, every strategy except `most_capable` fails over. Bandit strategies re-order the remaining arms from their current posteriors.

## Prompt mix

The harness builds a deterministic prompt set from `--seed` (default `42`):

- 40% easy arithmetic (`sum of A and B`)
- 35% medium arithmetic (rectangle area)
- 25% hard multi-step arithmetic

Each prompt has a known integer answer. Accuracy is exact-match on that integer. The live scorer accepts the expected integer anywhere in the model text after commas are stripped.

## Simulation profiles

These numbers are **transparent simulation parameters**, not measurements from OpenAI or Anthropic:

| Tier | Cost / request | Easy / medium / hard accuracy | Easy / medium / hard latency |
| --- | ---: | --- | --- |
| `frontier` | $0.0120 | 0.98 / 0.94 / 0.88 | 380 / 640 / 910 ms |
| `balanced` | $0.0030 | 0.95 / 0.86 / 0.70 | 220 / 360 / 540 ms |
| `fast-cheap` | $0.0004 | 0.90 / 0.71 / 0.46 | 90 / 140 / 210 ms |

Latency is jittered by a deterministic hash. Correctness is a deterministic Bernoulli draw from the tier/difficulty accuracy.

## Mid-run degradation shock

On a 1,000-prompt run, prompts 500–649 inclusive hit a shock on `balanced`: latency is multiplied by 4.5 and about 55% of those calls return `429`. Smaller `--prompts` values scale the same window. The shock exists so online bandits can be scored on adaptation rather than a stationary toy.

## Quality-aware bandit reward

Thompson sampling and UCB1 observe Cascade's composite reward:

- success
- answer quality (`1.0` if the integer matches, else `0.0`)
- normalized latency
- normalized cost

A cheap arm that returns the wrong integer therefore loses posterior mass even when the HTTP call succeeded.

## Live mode

```bash
PYTHONPATH=src python3 scripts/evaluate_routing.py --live --prompts 1000 --seed 42
```

`--live` maps tiers onto whatever is actually configured:

- `OPENAI_API_KEY` → `gpt-4o` / `gpt-4o-mini` unless overridden
- `ANTHROPIC_API_KEY` fills remaining frontier/balanced slots
- `GEMINI_API_KEY` fills remaining cheap/balanced slots
- a local Ollama server fills any tier that is still empty

If any tier is still unmapped, the script exits with a clear error. Live cost uses the same per-request accounting units as the simulation so the savings column stays comparable; it is not an invoice from the provider. Live latency and accuracy are measured from the real calls.

`cost_aware` still reads the harness difficulty label. A production gateway would not know that label unless the caller supplied it. The bandit strategies do not use the label.

## How to reproduce the default table

```bash
PYTHONPATH=src python3 scripts/evaluate_routing.py --prompts 1000 --seed 42
```

The command writes:

- `docs/assets/routing-evaluation.json`
- `docs/assets/routing-evaluation.svg`
- `docs/assets/routing-evaluation.png` when matplotlib is installed

## Verified simulation results

Calibrated simulation, 1,000 prompts, seed 42, with the balanced-tier shock on prompts 500–649:

| Strategy | Accuracy | Total Cost | P95 Latency | Success Rate | Cost Savings vs Frontier |
| --- | ---: | ---: | ---: | ---: | ---: |
| most_capable | 93.3% | $12.0000 | 962.4 ms | 100.0% | 0.0% |
| cheapest | 73.6% | $0.4000 | 219.1 ms | 100.0% | 96.7% |
| random | 83.7% | $4.9121 | 970.1 ms | 100.0% | 59.1% |
| cost_aware | 87.0% | $4.1456 | 979.9 ms | 100.0% | 65.5% |
| thompson_sampling | 80.1% | $2.7664 | 856.1 ms | 100.0% | 76.9% |
| ucb1 | 81.6% | $5.1537 | 905.6 ms | 100.0% | 57.1% |

![Routing strategy comparison](docs/assets/routing-evaluation.png)

`most_capable` wins accuracy and loses cost. `cheapest` wins cost and loses hard-prompt accuracy. `cost_aware` looks strong here because it is allowed to read the difficulty label. The quality-aware bandits do not get that label; they trade some accuracy for lower cost than frontier and they keep serving traffic through the balanced-tier shock by moving pulls onto healthier arms.

These figures describe the simulator. Re-run with `--live` before treating them as provider SLOs.
