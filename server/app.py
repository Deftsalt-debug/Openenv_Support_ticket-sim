# Copyright (c) 2026. Licensed under the BSD-style license.
"""Support triage over HTTP and WebSockets. Run one ASGI worker per store."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from models import TriageAction, TriageObservation
from server.practice_ui import router as practice_router
from server.sessions import Sessions
from server.support_triage_environment import SupportTriageEnvironment
from tasks import TASK_REGISTRY

COOKIE = "triage_session"
BODY_LIMIT = 32768
ORIGINS = [
    origin.strip()
    for origin in os.getenv("TRIAGE_ORIGINS", "").split(",")
    if origin.strip() and origin.strip() != "*"
]


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str = "task_1"
    seed: int = Field(42, strict=True, ge=-(2**63), lt=2**63)


class StepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: TriageAction


class HealthResponse(BaseModel):
    status: str = "ok"
    environment: str = "support_triage_env"
    version: str = "1.0.0"


class InputError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def decode(raw: bytes) -> dict[str, Any]:
    if len(raw) > BODY_LIMIT:
        raise InputError("Request exceeds 32 KiB", 413)
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise InputError("Invalid JSON") from exc
    if not isinstance(value, dict):
        raise InputError("Expected a JSON object")
    return value


async def body(request: Request, *, optional: bool = False) -> dict[str, Any]:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > BODY_LIMIT:
            raise InputError("Request exceeds 32 KiB", 413)
        data.extend(chunk)
    return {} if optional and not data else decode(bytes(data))


def start(env: SupportTriageEnvironment, payload: dict[str, Any]) -> TriageObservation:
    try:
        options = ResetRequest.model_validate(payload)
    except ValidationError as exc:
        raise InputError("Expected a task ID and an integer seed", 422) from exc
    if options.task_id not in TASK_REGISTRY:
        raise InputError("Unknown task", 422)
    return env.reset(task_id=options.task_id, seed=options.seed)


def advance(env: SupportTriageEnvironment, payload: dict[str, Any]) -> TriageObservation:
    try:
        action = (
            StepRequest.model_validate(payload).action
            if "action" in payload
            else TriageAction.model_validate(payload)
        )
    except ValidationError as exc:
        raise InputError("Invalid triage action", 422) from exc
    try:
        return env.step(action)
    except RuntimeError as exc:
        raise InputError("Reset before starting another episode", 409) from exc


def envelope(observation: TriageObservation) -> dict[str, Any]:
    data = observation.model_dump(mode="json")
    return {**data, "observation": data, "info": data["metadata"]}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        app.state.sessions.close()


def current(request: Request) -> SupportTriageEnvironment:
    store: Sessions = request.app.state.sessions
    env = store.get(request.cookies.get(COOKIE, ""))
    if env is None:
        raise InputError("Missing or expired episode. Reset and retain the session cookie.", 409)
    return env


def response(data: dict[str, Any], status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store"})


app = FastAPI(title="Support Triage Environment", version="1.0.0", lifespan=lifespan)
app.state.sessions = Sessions()
app.include_router(practice_router)
if ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )


@app.exception_handler(InputError)
async def bad_request(request: Request, exc: InputError) -> JSONResponse:
    return response({"error": str(exc)}, exc.status)


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "name": "support_triage_env",
        "version": "1.0.0",
        "status": "running",
        "practice": "/practice",
        "endpoints": ["/reset", "/step", "/state", "/health", "/metadata", "/session", "/ws"],
    }


@app.get("/health")
async def health() -> HealthResponse:
    return HealthResponse()


@app.get("/metadata")
async def metadata() -> dict[str, Any]:
    return SupportTriageEnvironment().get_metadata()


@app.post("/reset")
async def reset(request: Request) -> JSONResponse:
    """An empty body starts task_1. A failed reset leaves the previous episode intact."""
    payload = await body(request, optional=True)
    env = SupportTriageEnvironment()
    observation = start(env, payload)
    try:
        key = request.app.state.sessions.replace(request.cookies.get(COOKIE, ""), env)
    except OverflowError as exc:
        raise InputError("Server busy. Try again later.", 503) from exc
    result = response(envelope(observation))
    result.set_cookie(
        COOKIE, key, httponly=True, samesite="strict", secure=request.url.scheme == "https"
    )
    return result


@app.post("/step")
async def step(request: Request) -> JSONResponse:
    payload = await body(request)
    return response(envelope(advance(current(request), payload)))


@app.get("/state")
async def get_state(request: Request) -> JSONResponse:
    return response(current(request).state.model_dump(mode="json"))


@app.delete("/session")
async def release(request: Request) -> JSONResponse:
    request.app.state.sessions.remove(request.cookies.get(COOKIE, ""))
    result = response({"closed": True})
    result.delete_cookie(
        COOKIE, httponly=True, samesite="strict", secure=request.url.scheme == "https"
    )
    return result


def handle_message(env: SupportTriageEnvironment, raw: str) -> dict[str, Any]:
    payload = decode(raw.encode("utf-8"))
    kind = payload.pop("type", None)
    if kind == "state":
        return {"type": "state_result", "state": env.state.model_dump(mode="json")}
    if kind == "reset":
        return {"type": "reset_result", **envelope(start(env, payload))}
    if kind == "step":
        return {"type": "step_result", **envelope(advance(env, payload))}
    raise InputError("Unknown message type")


@app.websocket("/ws")
async def websocket_endpoint(socket: WebSocket) -> None:
    origin = socket.headers.get("origin")
    scheme = "https" if socket.url.scheme == "wss" else "http"
    if origin and origin not in ORIGINS and origin != f"{scheme}://{socket.url.netloc}":
        await socket.close(code=1008)
        return
    await socket.accept()
    env = SupportTriageEnvironment()
    try:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                break
            try:
                if "text" not in message:
                    raise InputError("Send a JSON text frame")
                data = handle_message(env, message["text"])
            except InputError as exc:
                data = {"type": "error", "error": str(exc)}
            await socket.send_json(data)
    except WebSocketDisconnect:
        pass
    finally:
        env.close()


def main() -> None:
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        ws_max_size=BODY_LIMIT,
    )


if __name__ == "__main__":
    main()
