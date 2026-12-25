"""FastAPI dependencies."""

from __future__ import annotations

from typing import cast

from fastapi import Request

from cascade.pipeline import GatewayPipeline, GatewayRuntime


def get_runtime(request: Request) -> GatewayRuntime:
    return cast(GatewayRuntime, request.app.state.runtime)


def get_pipeline(request: Request) -> GatewayPipeline:
    return cast(GatewayPipeline, request.app.state.pipeline)


def bearer_token(request: Request) -> str | None:
    header = request.headers.get("authorization")
    if not header:
        return request.headers.get("x-api-key")
    scheme, _, token = header.partition(" ")
    if scheme.lower() == "bearer":
        return token.strip()
    return header.strip()
