"""Online multi-armed bandit router with discounted Thompson sampling and UCB1."""

from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass, field
from typing import Literal

from cascade.settings import BanditConfig, RouteConfig, RouteTarget


@dataclass
class ArmPosterior:
    key: str
    alpha: float
    beta: float
    quality_alpha: float
    quality_beta: float
    pulls: int = 0
    successes: int = 0
    failures: int = 0
    reward_sum: float = 0.0
    latency_ewma_ms: float = 0.0
    cost_ewma: float = 0.0
    quality_ewma: float = 0.0
    quality_samples: int = 0

    @property
    def mean(self) -> float:
        total = self.alpha + self.beta
        if total <= 0:
            return 0.5
        return self.alpha / total

    @property
    def quality_mean(self) -> float:
        total = self.quality_alpha + self.quality_beta
        if total <= 0:
            return 0.5
        return self.quality_alpha / total

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "key": self.key,
            "alpha": self.alpha,
            "beta": self.beta,
            "mean": self.mean,
            "quality_alpha": self.quality_alpha,
            "quality_beta": self.quality_beta,
            "quality_mean": self.quality_mean,
            "quality_ewma": self.quality_ewma,
            "quality_samples": self.quality_samples,
            "pulls": self.pulls,
            "successes": self.successes,
            "failures": self.failures,
            "reward_sum": self.reward_sum,
            "latency_ewma_ms": self.latency_ewma_ms,
            "cost_ewma": self.cost_ewma,
        }


@dataclass
class BanditSnapshot:
    algorithm: str
    arms: list[dict[str, float | int | str]] = field(default_factory=list)
    regret: float = 0.0
    pulls: int = 0


class BanditRouter:
    """Per-arm discounted posteriors over a multi-objective reward in [0, 1]."""

    def __init__(self, config: BanditConfig | None = None, rng: random.Random | None = None) -> None:
        self.config = config or BanditConfig()
        self.rng = rng or random.Random()
        self._arms: dict[str, ArmPosterior] = {}
        self._lock = threading.Lock()
        self.regret = 0.0
        self.total_pulls = 0

    def arm_key(self, target: RouteTarget) -> str:
        return f"{target.provider}:{target.model}"

    def _arm(self, key: str) -> ArmPosterior:
        arm = self._arms.get(key)
        if arm is None:
            arm = ArmPosterior(
                key=key,
                alpha=self.config.prior_alpha,
                beta=self.config.prior_beta,
                quality_alpha=self.config.prior_alpha,
                quality_beta=self.config.prior_beta,
            )
            self._arms[key] = arm
        return arm

    def _quality_or_default(self, success: bool, quality: float | None) -> float:
        if quality is None:
            return 1.0 if success else 0.0
        return min(1.0, max(0.0, quality))

    def reward(
        self,
        *,
        success: bool,
        latency_ms: float,
        cost_weight: float,
        quality: float | None = None,
    ) -> float:
        success_score = 1.0 if success else 0.0
        quality_score = self._quality_or_default(success, quality)
        latency_norm = max(self.config.latency_norm_ms, 1.0)
        latency_score = 1.0 - min(1.0, max(0.0, latency_ms) / latency_norm)
        cost_score = 1.0 - min(1.0, max(0.0, cost_weight) / max(self.config.cost_norm, 1e-6))
        weights = (
            self.config.weight_success
            + self.config.weight_quality
            + self.config.weight_latency
            + self.config.weight_cost
        ) or 1.0
        raw = (
            self.config.weight_success * success_score
            + self.config.weight_quality * quality_score
            + self.config.weight_latency * latency_score
            + self.config.weight_cost * cost_score
        ) / weights
        return min(1.0, max(0.0, raw))

    def _apply_quality(self, arm: ArmPosterior, quality: float) -> None:
        decay = min(1.0, max(0.0, self.config.decay))
        arm.quality_alpha = self.config.prior_alpha + decay * (arm.quality_alpha - self.config.prior_alpha) + quality
        quality_gap = arm.quality_beta - self.config.prior_beta
        arm.quality_beta = self.config.prior_beta + decay * quality_gap + (1.0 - quality)
        arm.quality_alpha = max(1e-6, arm.quality_alpha)
        arm.quality_beta = max(1e-6, arm.quality_beta)
        if arm.quality_samples == 0:
            arm.quality_ewma = quality
        else:
            arm.quality_ewma = 0.3 * quality + 0.7 * arm.quality_ewma
        arm.quality_samples += 1

    def observe(
        self,
        target: RouteTarget,
        *,
        success: bool,
        latency_ms: float,
        cost_weight: float | None = None,
        quality: float | None = None,
    ) -> float:
        key = self.arm_key(target)
        with self._lock:
            arm = self._arm(key)
            quality_score = self._quality_or_default(success, quality)
            reward = self.reward(
                success=success,
                latency_ms=latency_ms,
                cost_weight=target.cost_weight if cost_weight is None else cost_weight,
                quality=quality_score,
            )
            decay = min(1.0, max(0.0, self.config.decay))
            # Keep the cold-start prior mass and discount historical observations.
            arm.alpha = self.config.prior_alpha + decay * (arm.alpha - self.config.prior_alpha) + reward
            arm.beta = self.config.prior_beta + decay * (arm.beta - self.config.prior_beta) + (1.0 - reward)
            arm.pulls += 1
            arm.reward_sum += reward
            if success:
                arm.successes += 1
            else:
                arm.failures += 1
            if arm.latency_ewma_ms == 0.0:
                arm.latency_ewma_ms = latency_ms
            else:
                arm.latency_ewma_ms = 0.3 * latency_ms + 0.7 * arm.latency_ewma_ms
            cost = target.cost_weight if cost_weight is None else cost_weight
            if arm.cost_ewma == 0.0:
                arm.cost_ewma = cost
            else:
                arm.cost_ewma = 0.3 * cost + 0.7 * arm.cost_ewma
            self._apply_quality(arm, quality_score)
            self.total_pulls += 1
            best = max((item.mean for item in self._arms.values()), default=arm.mean)
            self.regret += max(0.0, best - arm.mean)
            return reward

    def revise_quality(
        self,
        target: RouteTarget,
        *,
        success: bool,
        latency_ms: float,
        cost_weight: float,
        previous_reward: float,
        quality: float,
    ) -> float:
        """Replace a prior observation's quality without counting another pull."""
        key = self.arm_key(target)
        with self._lock:
            arm = self._arm(key)
            quality_score = self._quality_or_default(success, quality)
            reward = self.reward(
                success=success,
                latency_ms=latency_ms,
                cost_weight=cost_weight,
                quality=quality_score,
            )
            arm.alpha += reward - previous_reward
            arm.beta += previous_reward - reward
            arm.alpha = max(1e-6, arm.alpha)
            arm.beta = max(1e-6, arm.beta)
            arm.reward_sum += reward - previous_reward
            # Explicit labels are trusted more than the original heuristic sample.
            self._apply_quality(arm, quality_score)
            return reward

    def _sample(self, arm: ArmPosterior, algorithm: Literal["thompson", "ucb1"]) -> float:
        if algorithm == "ucb1":
            total = max(1, self.total_pulls)
            bonus = self.config.ucb_c * math.sqrt(math.log(total + 1) / max(arm.pulls, 1))
            return 0.75 * arm.mean + 0.25 * arm.quality_mean + bonus
        # Thompson sample from the Beta posterior. random.betavariate is available in stdlib.
        alpha = max(arm.alpha, 1e-6)
        beta = max(arm.beta, 1e-6)
        sampled = self.rng.betavariate(alpha, beta)
        return 0.75 * sampled + 0.25 * arm.quality_mean

    def order(self, route: RouteConfig) -> list[RouteTarget]:
        targets = list(route.targets)
        if not targets:
            return targets
        with self._lock:
            algorithm: Literal["thompson", "ucb1"] = route.bandit_algorithm or self.config.algorithm
            unseen: list[RouteTarget] = []
            seen: list[RouteTarget] = []
            if self.config.explore_unseen:
                for target in targets:
                    arm = self._arm(self.arm_key(target))
                    if arm.pulls == 0:
                        unseen.append(target)
                    else:
                        seen.append(target)
            else:
                seen = targets
            scored: list[tuple[float, int, RouteTarget]] = []
            for index, target in enumerate(seen):
                arm = self._arm(self.arm_key(target))
                scored.append((self._sample(arm, algorithm), -index, target))
            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
            ordered = unseen + [item[2] for item in scored]
            epsilon = min(
                1.0, max(0.0, route.bandit_epsilon if route.bandit_epsilon is not None else self.config.epsilon)
            )
            if epsilon > 0 and self.rng.random() < epsilon and len(ordered) > 1:
                pick = self.rng.randrange(len(ordered))
                chosen = ordered.pop(pick)
                ordered.insert(0, chosen)
            return ordered

    def arm_stats(self, key: str) -> tuple[float, int]:
        with self._lock:
            arm = self._arm(key)
            return arm.mean, arm.pulls

    def arm_quality(self, key: str) -> float:
        with self._lock:
            return self._arm(key).quality_mean

    def snapshot(self) -> BanditSnapshot:
        with self._lock:
            return BanditSnapshot(
                algorithm=self.config.algorithm,
                arms=[self._arms[key].to_dict() for key in sorted(self._arms)],
                regret=self.regret,
                pulls=self.total_pulls,
            )

    def reset(self) -> None:
        with self._lock:
            self._arms.clear()
            self.regret = 0.0
            self.total_pulls = 0
