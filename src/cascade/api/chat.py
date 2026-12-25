"""OpenAI-compatible chat, embeddings, and models endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from cascade.api.deps import bearer_token, get_pipeline
from cascade.errors import CascadeError
from cascade.schemas import ChatCompletionRequest, EmbeddingRequest, FeedbackRequest

router = APIRouter()


def _error_response(exc: CascadeError) -> JSONResponse:
    return JSONResponse(exc.to_payload(), status_code=exc.status_code, headers=exc.headers)


@router.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest) -> Response:
    pipeline = get_pipeline(request)
    try:
        if body.stream:
            generator, headers = await pipeline.stream_chat(bearer_token(request), body)
            headers = {
                **headers,
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            }
            return StreamingResponse(generator, media_type="text/event-stream", headers=headers)
        payload, headers, status = await pipeline.chat(bearer_token(request), body)
        return JSONResponse(payload, status_code=status, headers=headers)
    except CascadeError as exc:
        return _error_response(exc)


@router.post("/v1/embeddings")
async def embeddings(request: Request, body: EmbeddingRequest) -> JSONResponse:
    pipeline = get_pipeline(request)
    try:
        payload, headers, status = await pipeline.embeddings(bearer_token(request), body)
        return JSONResponse(payload, status_code=status, headers=headers)
    except CascadeError as exc:
        return _error_response(exc)


@router.post("/v1/feedback")
async def feedback(request: Request, body: FeedbackRequest) -> JSONResponse:
    pipeline = get_pipeline(request)
    try:
        payload = await pipeline.submit_feedback(bearer_token(request), body.request_id, body.score)
        return JSONResponse(payload)
    except CascadeError as exc:
        return _error_response(exc)


@router.get("/v1/models")
async def models(request: Request) -> JSONResponse:
    pipeline = get_pipeline(request)
    try:
        payload = await pipeline.list_models(bearer_token(request))
        return JSONResponse(payload)
    except CascadeError as exc:
        return _error_response(exc)
