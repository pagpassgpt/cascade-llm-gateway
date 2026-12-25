"""Admin control-plane API."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from cascade.auth.rbac import require_admin
from cascade.budget.accountant import micro_to_usd
from cascade.controlplane.chaos import ChaosConfig
from cascade.errors import CascadeError
from cascade.schemas import ChaosUpdate, KeyCreate, RouteUpdate, TeamCreate, TeamUpdate

router = APIRouter(prefix="/admin")


def _admin(request: Request) -> None:
    require_admin(request.headers.get("authorization"), request.app.state.settings.admin_token)


def _error(exc: CascadeError) -> JSONResponse:
    return JSONResponse(exc.to_payload(), status_code=exc.status_code, headers=exc.headers)


@router.get("/status")
async def status(request: Request) -> JSONResponse:
    try:
        _admin(request)
        runtime = request.app.state.runtime
        teams = await runtime.control.list_teams()
        team_views = []
        for team in teams:
            snap = await runtime.budgets.snapshot(team.id, team.hard_budget_usd)
            team_views.append(
                {
                    "id": team.id,
                    "name": team.name,
                    "rpm": team.rpm,
                    "tpm": team.tpm,
                    "soft_budget_usd": team.soft_budget_usd,
                    "hard_budget_usd": team.hard_budget_usd,
                    "spent_usd": micro_to_usd(snap.spent_micro),
                    "reserved_usd": micro_to_usd(snap.reserved_micro),
                    "utilization": (
                        micro_to_usd(snap.spent_micro) / team.hard_budget_usd if team.hard_budget_usd else 0.0
                    ),
                }
            )
        circuits = [
            {
                "key": snap.key,
                "state": snap.state.value,
                "failure_rate": snap.failure_rate,
                "requests": snap.requests,
                "failures": snap.failures,
            }
            for snap in await runtime.engine.circuits.snapshots()
        ]
        providers = await request.app.state.providers.health()
        return JSONResponse(
            {
                "teams": team_views,
                "circuits": circuits,
                "providers": providers,
                "chaos": [cfg.to_dict() for cfg in request.app.state.chaos.all()],
                "routes": [route.model_dump() for route in await runtime.control.list_routes()],
                "recent_requests": await runtime.control.recent_requests(40),
                "events": await runtime.control.recent_events(20),
                "latency_ewma_ms": runtime.engine.latency.snapshot(),
                "bandit": {
                    "algorithm": runtime.engine.bandit.snapshot().algorithm,
                    "regret": runtime.engine.bandit.snapshot().regret,
                    "pulls": runtime.engine.bandit.snapshot().pulls,
                    "arms": runtime.engine.bandit.snapshot().arms,
                },
                "semantic_cache": runtime.semantic.stats(),
                "shadow": runtime.shadow.stats.to_dict(),
                "singleflight": runtime.singleflight.stats(),
            }
        )
    except CascadeError as exc:
        return _error(exc)


@router.get("/teams")
async def list_teams(request: Request) -> JSONResponse:
    try:
        _admin(request)
        teams = await request.app.state.runtime.control.list_teams()
        return JSONResponse({"data": [team.__dict__ for team in teams]})
    except CascadeError as exc:
        return _error(exc)


@router.post("/teams")
async def create_team(request: Request, body: TeamCreate) -> JSONResponse:
    try:
        _admin(request)
        team = await request.app.state.runtime.control.create_team(body.model_dump())
        return JSONResponse(team.__dict__, status_code=201)
    except CascadeError as exc:
        return _error(exc)


@router.patch("/teams/{team_id}")
async def update_team(team_id: str, request: Request, body: TeamUpdate) -> JSONResponse:
    try:
        _admin(request)
        team = await request.app.state.runtime.control.update_team(team_id, body.model_dump(exclude_none=True))
        return JSONResponse(team.__dict__)
    except CascadeError as exc:
        return _error(exc)


@router.get("/keys")
async def list_keys(request: Request) -> JSONResponse:
    try:
        _admin(request)
        keys = await request.app.state.runtime.keys.list_all()
        return JSONResponse({"data": [request.app.state.runtime.keys.public_view(k) for k in keys]})
    except CascadeError as exc:
        return _error(exc)


@router.post("/keys")
async def create_key(request: Request, body: KeyCreate) -> JSONResponse:
    try:
        _admin(request)
        await request.app.state.runtime.control.get_team(body.team_id)
        record, secret = await request.app.state.runtime.keys.create(
            team_id=body.team_id, name=body.name, rpm=body.rpm, tpm=body.tpm
        )
        view = request.app.state.runtime.keys.public_view(record)
        view["key"] = secret
        return JSONResponse(view, status_code=201)
    except CascadeError as exc:
        return _error(exc)


@router.post("/keys/{key_id}/disable")
async def disable_key(key_id: str, request: Request) -> JSONResponse:
    try:
        _admin(request)
        record = await request.app.state.runtime.keys.disable(key_id)
        return JSONResponse(request.app.state.runtime.keys.public_view(record))
    except CascadeError as exc:
        return _error(exc)


@router.get("/routes")
async def list_routes(request: Request) -> JSONResponse:
    try:
        _admin(request)
        routes = await request.app.state.runtime.control.list_routes()
        return JSONResponse({"data": [route.model_dump() for route in routes]})
    except CascadeError as exc:
        return _error(exc)


@router.put("/routes")
async def upsert_route(request: Request, body: RouteUpdate) -> JSONResponse:
    try:
        _admin(request)
        route = await request.app.state.runtime.control.upsert_route(body.model_dump())
        return JSONResponse(route.model_dump())
    except CascadeError as exc:
        return _error(exc)


@router.get("/circuits")
async def circuits(request: Request) -> JSONResponse:
    try:
        _admin(request)
        snaps = await request.app.state.runtime.engine.circuits.snapshots()
        return JSONResponse(
            {
                "data": [
                    {
                        "key": snap.key,
                        "state": snap.state.value,
                        "failure_rate": snap.failure_rate,
                        "requests": snap.requests,
                        "failures": snap.failures,
                        "successes": snap.successes,
                    }
                    for snap in snaps
                ]
            }
        )
    except CascadeError as exc:
        return _error(exc)


@router.post("/circuits/reset")
async def reset_circuits(request: Request) -> JSONResponse:
    try:
        _admin(request)
        payload: dict[str, Any] = {}
        if request.headers.get("content-type", "").startswith("application/json"):
            payload = await request.json()
        key = payload.get("key")
        circuits = request.app.state.runtime.engine.circuits
        if key:
            await circuits.reset(str(key))
        else:
            await circuits.reset_all()
        return JSONResponse({"status": "reset", "key": key})
    except CascadeError as exc:
        return _error(exc)


@router.get("/chaos")
async def get_chaos(request: Request) -> JSONResponse:
    try:
        _admin(request)
        return JSONResponse({"data": [cfg.to_dict() for cfg in request.app.state.chaos.all()]})
    except CascadeError as exc:
        return _error(exc)


@router.post("/chaos")
async def set_chaos(request: Request, body: ChaosUpdate) -> JSONResponse:
    try:
        _admin(request)
        current = request.app.state.chaos.get(body.provider)
        updated = ChaosConfig(
            provider=body.provider,
            enabled=body.enabled,
            force_status=body.force_status if body.force_status is not None else current.force_status,
            latency_ms=body.latency_ms if body.latency_ms is not None else current.latency_ms,
            ttft_ms=body.ttft_ms if body.ttft_ms is not None else current.ttft_ms,
            error_rate=body.error_rate if body.error_rate is not None else current.error_rate,
            timeout_rate=body.timeout_rate if body.timeout_rate is not None else current.timeout_rate,
            midstream_drop_rate=(
                body.midstream_drop_rate if body.midstream_drop_rate is not None else current.midstream_drop_rate
            ),
            drop_after_tokens=(
                body.drop_after_tokens if body.drop_after_tokens is not None else current.drop_after_tokens
            ),
        )
        request.app.state.chaos.set(updated)
        return JSONResponse(updated.to_dict())
    except CascadeError as exc:
        return _error(exc)


@router.delete("/chaos")
async def clear_chaos(request: Request) -> JSONResponse:
    try:
        _admin(request)
        provider = request.query_params.get("provider")
        request.app.state.chaos.clear(provider)
        return JSONResponse({"status": "cleared", "provider": provider})
    except CascadeError as exc:
        return _error(exc)


@router.get("/requests")
async def recent_requests(request: Request) -> JSONResponse:
    try:
        _admin(request)
        limit = int(request.query_params.get("limit", "50"))
        return JSONResponse({"data": await request.app.state.runtime.control.recent_requests(limit)})
    except CascadeError as exc:
        return _error(exc)


@router.get("/bandit")
async def bandit_status(request: Request) -> JSONResponse:
    try:
        _admin(request)
        snapshot = request.app.state.runtime.engine.bandit.snapshot()
        return JSONResponse(
            {
                "algorithm": snapshot.algorithm,
                "regret": snapshot.regret,
                "pulls": snapshot.pulls,
                "arms": snapshot.arms,
            }
        )
    except CascadeError as exc:
        return _error(exc)


@router.get("/semantic")
async def semantic_status(request: Request) -> JSONResponse:
    try:
        _admin(request)
        return JSONResponse(request.app.state.runtime.semantic.stats())
    except CascadeError as exc:
        return _error(exc)


@router.get("/shadow/stats")
async def shadow_stats(request: Request) -> JSONResponse:
    try:
        _admin(request)
        return JSONResponse(request.app.state.runtime.shadow.stats.to_dict())
    except CascadeError as exc:
        return _error(exc)


@router.get("/pricing")
async def pricing(request: Request) -> JSONResponse:
    try:
        _admin(request)
        return JSONResponse(request.app.state.runtime.pricing.as_dict())
    except CascadeError as exc:
        return _error(exc)
