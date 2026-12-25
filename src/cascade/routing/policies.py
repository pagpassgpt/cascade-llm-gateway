"""Target ordering for priority, latency, and cost strategies."""

from __future__ import annotations

from cascade.settings import RouteConfig, RouteTarget


def order_targets(
    route: RouteConfig,
    *,
    latency_ms: dict[str, float] | None = None,
) -> list[RouteTarget]:
    targets = list(route.targets)
    if route.strategy == "priority":
        return targets
    if route.strategy == "cost":
        return sorted(targets, key=lambda item: (item.cost_weight, item.provider, item.model))
    if route.strategy == "bandit":
        # Bandit ordering is stateful and owned by BanditRouter; keep config order as a fallback.
        return targets
    latencies = latency_ms or {}
    return sorted(
        targets,
        key=lambda item: (
            latencies.get(f"{item.provider}:{item.model}", latencies.get(item.provider, 0.0)),
            item.provider,
        ),
    )


def alias_map(routes: list[RouteConfig]) -> dict[str, RouteConfig]:
    return {route.alias: route for route in routes}
