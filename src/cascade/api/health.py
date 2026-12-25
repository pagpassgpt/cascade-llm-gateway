"""Health, readiness, and metrics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

from cascade import __version__

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "cascade", "version": __version__}


@router.get("/ready")
async def ready(request: Request) -> dict[str, object]:
    runtime = request.app.state.runtime
    store_ok = await runtime.control.store.ping()
    providers = await request.app.state.providers.health()
    ready_flag = store_ok and any(providers.values()) if providers else store_ok
    return {"status": "ready" if ready_flag else "degraded", "store": store_ok, "providers": providers}


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    payload, content_type = request.app.state.runtime.metrics.render()
    # Refresh circuit gauges on scrape.
    circuits = request.app.state.runtime.engine.circuits
    for snap in await circuits.snapshots():
        circuits_state = circuits.state_code(snap.state)
        request.app.state.runtime.metrics.circuit_state.labels(snap.key).set(circuits_state)
    return Response(content=payload, media_type=content_type)
