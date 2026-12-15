"""Shared OpenAI-compatible API metadata and optional transport authentication."""
import asyncio
import hmac
import logging
from math import isfinite
import re

from aiohttp import web

logger = logging.getLogger(__name__)

_BEARER_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+={0,}", re.ASCII)
_ERROR_TYPES = {
    401: "authentication_error",
    429: "rate_limit_error",
    500: "server_error",
    503: "server_error",
    504: "server_error",
}


def openai_error(status, message, *, code=None, param=None, headers=None):
    return web.json_response(
        {
            "error": {
                "message": message,
                "type": _ERROR_TYPES.get(status, "invalid_request_error"),
                "code": code,
                "param": param,
            }
        },
        status=status,
        headers=headers,
    )


def validate_api_key(key):
    if key and not _BEARER_TOKEN.fullmatch(key):
        raise ValueError("STT_API_KEY must be a valid ASCII Bearer token")


def bearer_middleware(key):
    """Protect HTTP requests and WS handshakes, except the local health probe."""
    validate_api_key(key)
    expected = key.encode("ascii")

    @web.middleware
    async def require_bearer(request, handler):
        if request.path == "/health" and request.method in {"GET", "HEAD"}:
            return await handler(request)
        values = request.headers.getall("Authorization", [])
        if len(values) == 1:
            scheme, separator, supplied = values[0].partition(" ")
            if (
                scheme.lower() == "bearer"
                and separator
                and _BEARER_TOKEN.fullmatch(supplied)
                and hmac.compare_digest(supplied.encode("ascii"), expected)
            ):
                return await handler(request)
        return openai_error(
            401,
            "A valid Bearer API key is required",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return require_bearer


def capacity_middleware(max_ws_connections, max_file_requests, file_timeout_seconds):
    """Admit bounded HTTP work and upgrade sessions without an unbounded queue."""
    if max_ws_connections < 1 or max_file_requests < 1:
        raise ValueError("STT capacity limits must be positive")
    if not isfinite(file_timeout_seconds) or file_timeout_seconds <= 0:
        raise ValueError("STT_FILE_TIMEOUT_SECONDS must be finite and positive")
    limits = {"ws": max_ws_connections, "file": max_file_requests}
    active = {"ws": 0, "file": 0}

    @web.middleware
    async def enforce_capacity(request, handler):
        if request.method == "GET" and request.path in {"/", "/ws", "/v1/realtime"}:
            kind = "ws"
        elif request.method == "POST" and request.path == "/v1/audio/transcriptions":
            kind = "file"
        else:
            return await handler(request)
        if active[kind] >= limits[kind]:
            logger.warning("stt.capacity.rejected transport=%s", kind)
            return openai_error(
                429, "STT server is at capacity", code="server_busy",
                headers={"Retry-After": "1"},
            )
        active[kind] += 1
        logger.info("stt.capacity.admitted transport=%s active=%d", kind, active[kind])
        try:
            if kind != "file":
                return await handler(request)
            deadline = asyncio.timeout(file_timeout_seconds)
            try:
                async with deadline:
                    return await handler(request)
            except TimeoutError:
                if not deadline.expired():
                    raise
                logger.warning("stt.file.timeout")
                response = openai_error(
                    504, "File transcription exceeded the time limit", code="request_timeout"
                )
                # The upload body may be only partly read. Do not reuse its connection.
                response.force_close()
                return response
        finally:
            active[kind] -= 1
            logger.info("stt.capacity.released transport=%s active=%d", kind, active[kind])

    return enforce_capacity


def add_model_routes(app, model_name):
    model = {
        "id": model_name,
        "object": "model",
        # This local server does not track a model creation timestamp.
        "created": 0,
        "owned_by": "reazon-research",
    }

    async def list_models(request):
        return web.json_response({"object": "list", "data": [model]})

    async def get_model(request):
        if request.match_info["model"] != model_name:
            return openai_error(
                404, "The model does not exist", code="model_not_found", param="model"
            )
        return web.json_response(model)

    app.router.add_get("/v1/models", list_models)
    app.router.add_get("/v1/models/{model}", get_model)
