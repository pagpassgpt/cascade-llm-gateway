"""Persistent control-plane records for teams, routes, and recent requests."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from cascade.errors import NotFoundError, ValidationError
from cascade.ids import new_id
from cascade.settings import GatewayFileConfig, RouteConfig, RouteTarget, TeamSeed
from cascade.store.base import Store


@dataclass
class TeamRecord:
    id: str
    name: str
    rpm: int
    tpm: int
    burst_rpm: int
    burst_tpm: int
    soft_budget_usd: float
    hard_budget_usd: float
    allowed_models: list[str] = field(default_factory=lambda: ["*"])

    def allows(self, model: str) -> bool:
        return "*" in self.allowed_models or model in self.allowed_models

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> TeamRecord:
        return cls(**json.loads(raw))

    @classmethod
    def from_seed(cls, seed: TeamSeed) -> TeamRecord:
        return cls(
            id=seed.id,
            name=seed.name,
            rpm=seed.rpm,
            tpm=seed.tpm,
            burst_rpm=seed.burst_rpm,
            burst_tpm=seed.burst_tpm,
            soft_budget_usd=seed.soft_budget_usd,
            hard_budget_usd=seed.hard_budget_usd,
            allowed_models=list(seed.allowed_models),
        )


class ControlPlane:
    TEAMS = "cp:teams"
    ROUTES = "cp:routes"
    REQUESTS = "cp:requests"
    EVENTS = "cp:events"

    def __init__(self, store: Store, file_config: GatewayFileConfig) -> None:
        self.store = store
        self.file_config = file_config
        self.request_log_size = file_config.request_log_size

    async def bootstrap(self) -> None:
        existing = await self.store.hash_getall(self.TEAMS)
        if not existing:
            for seed in self.file_config.teams:
                await self.put_team(TeamRecord.from_seed(seed))
        routes = await self.store.hash_getall(self.ROUTES)
        if not routes:
            for route in self.file_config.routes:
                await self.put_route(route)

    async def put_team(self, team: TeamRecord) -> TeamRecord:
        if team.hard_budget_usd < team.soft_budget_usd:
            raise ValidationError("hard budget must be >= soft budget")
        await self.store.hash_set(self.TEAMS, team.id, team.to_json())
        return team

    async def get_team(self, team_id: str) -> TeamRecord:
        raw = await self.store.hash_get(self.TEAMS, team_id)
        if raw is None:
            raise NotFoundError(f"unknown team: {team_id}")
        return TeamRecord.from_json(raw)

    async def list_teams(self) -> list[TeamRecord]:
        data = await self.store.hash_getall(self.TEAMS)
        return [TeamRecord.from_json(value) for value in data.values()]

    async def create_team(self, payload: dict[str, Any]) -> TeamRecord:
        team = TeamRecord(
            id=payload.get("id") or new_id("team"),
            name=payload["name"],
            rpm=int(payload.get("rpm", 120)),
            tpm=int(payload.get("tpm", 200_000)),
            burst_rpm=int(payload.get("burst_rpm") or payload.get("rpm", 120)),
            burst_tpm=int(payload.get("burst_tpm") or max(1000, int(payload.get("tpm", 200_000) // 5))),
            soft_budget_usd=float(payload.get("soft_budget_usd", 50.0)),
            hard_budget_usd=float(payload.get("hard_budget_usd", 100.0)),
            allowed_models=list(payload.get("allowed_models") or ["*"]),
        )
        return await self.put_team(team)

    async def update_team(self, team_id: str, payload: dict[str, Any]) -> TeamRecord:
        team = await self.get_team(team_id)
        for field_name in (
            "name",
            "rpm",
            "tpm",
            "burst_rpm",
            "burst_tpm",
            "soft_budget_usd",
            "hard_budget_usd",
            "allowed_models",
        ):
            if field_name in payload and payload[field_name] is not None:
                setattr(team, field_name, payload[field_name])
        return await self.put_team(team)

    async def put_route(self, route: RouteConfig) -> RouteConfig:
        await self.store.hash_set(self.ROUTES, route.alias, route.model_dump_json())
        return route

    async def get_route(self, alias: str) -> RouteConfig | None:
        raw = await self.store.hash_get(self.ROUTES, alias)
        if raw is None:
            return None
        return RouteConfig.model_validate_json(raw)

    async def list_routes(self) -> list[RouteConfig]:
        data = await self.store.hash_getall(self.ROUTES)
        return [RouteConfig.model_validate_json(value) for value in data.values()]

    async def upsert_route(self, payload: dict[str, Any]) -> RouteConfig:
        route = RouteConfig.model_validate(payload)
        return await self.put_route(route)

    async def resolve_route(self, model: str) -> RouteConfig:
        route = await self.get_route(model)
        if route is not None:
            return route
        # Direct provider model: synthesize a single-target priority route if any
        # configured provider advertises the model.
        for provider in self.file_config.providers:
            if model in provider.models or not provider.models:
                return RouteConfig(
                    alias=model,
                    strategy="priority",
                    targets=[RouteTarget(provider=provider.name, model=model)],
                )
        raise NotFoundError(f"unknown model or alias: {model}")

    async def log_request(self, entry: dict[str, Any]) -> None:
        entry = dict(entry)
        entry.setdefault("ts", time.time())
        await self.store.list_push(self.REQUESTS, json.dumps(entry, separators=(",", ":")), self.request_log_size)

    async def recent_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        raw = await self.store.list_range(self.REQUESTS, 0, max(0, limit - 1))
        return [json.loads(item) for item in raw]

    async def emit_event(self, event: dict[str, Any]) -> None:
        payload = dict(event)
        payload.setdefault("ts", time.time())
        await self.store.list_push(self.EVENTS, json.dumps(payload, separators=(",", ":")), 200)

    async def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        raw = await self.store.list_range(self.EVENTS, 0, max(0, limit - 1))
        return [json.loads(item) for item in raw]
