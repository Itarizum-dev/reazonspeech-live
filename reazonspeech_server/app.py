import asyncio
import json
import logging
from math import isfinite

import numpy as np
from aiohttp import BodyPartReader, WSMsgType, web
from multidict import MultiDict

from .api_contract import add_model_routes, bearer_middleware, capacity_middleware, openai_error
from .audio import AudioTooLong, DecoderUnavailable, DecodeTimedOut, MAX_UPLOAD_BYTES, decode_audio
from .config import Settings
from .realtime import realtime
from .vad import split_speech

logger = logging.getLogger(__name__)
RUNTIME_KEY = web.AppKey("runtime")
WS_INIT_TIMEOUT_KEY = web.AppKey("ws_init_timeout_seconds", float)


async def health(request):
    return web.json_response({"status": "ok", "model": request.app[RUNTIME_KEY].model_name})


async def websocket(request):
    runtime = request.app[RUNTIME_KEY]
    socket = web.WebSocketResponse(heartbeat=30)
    await socket.prepare(request)
    uid = ""
    try:
        try:
            first = await socket.receive(timeout=request.app[WS_INIT_TIMEOUT_KEY])
        except TimeoutError:
            await socket.close(code=1008, message=b"initial configuration timed out")
            return socket
        if first.type != WSMsgType.TEXT:
            await socket.send_json({"error": "initial JSON configuration is required"})
            await socket.close(code=1003, message=b"initial JSON required")
            return socket
        try:
            configuration = json.loads(first.data)
            if not isinstance(configuration, dict):
                raise ValueError("configuration must be a JSON object")
            uid = str(configuration.get("uid", ""))
            if configuration.get("task", "transcribe") != "transcribe":
                raise ValueError("only task=transcribe is supported")
        except (json.JSONDecodeError, ValueError) as error:
            await socket.send_json({"uid": uid, "error": str(error)})
            await socket.close(code=1003, message=b"invalid configuration")
            return socket

        segmenter = runtime.create_segmenter()
        logger.info("stt.ws.connected")
        await socket.send_json(
            {"uid": uid, "message": "SERVER_READY", "backend": runtime.model_name}
        )

        async for message in socket:
            if message.type == WSMsgType.BINARY:
                if len(message.data) % 4:
                    await socket.send_json({"uid": uid, "error": "PCM payload must contain float32 samples"})
                    continue
                samples = np.frombuffer(message.data, dtype="<f4").astype(np.float32, copy=True)
                for speech, start, end in segmenter.accept(samples):
                    logger.info("stt.ws.speech samples=%d", len(speech))
                    try:
                        text = (await runtime.transcribe(speech)).strip()
                    except Exception:
                        logger.error("stt.ws.transcription_failed")
                        await socket.send_json({"uid": uid, "error": "transcription failed"})
                        continue
                    if text:
                        await socket.send_json(
                            {
                                "uid": uid,
                                "segments": [
                                    {
                                        "text": text,
                                        "completed": True,
                                        "start": round(start, 3),
                                        "end": round(end, 3),
                                    }
                                ],
                            }
                        )
                        logger.info("stt.ws.transcription_completed")
            elif message.type == WSMsgType.ERROR:
                logger.warning("stt.ws.transport_error")
                break
    except (ConnectionError, asyncio.CancelledError):
        raise
    finally:
        logger.info("stt.ws.disconnected")
    return socket


FORM_FIELDS = frozenset({
    "file", "model", "language", "prompt", "response_format", "stream", "temperature",
    "timestamp_granularities[]", "timestamp_granularities", "chunking_strategy", "include[]", "include",
})


class InvalidForm(ValueError):
    def __init__(self, message, param=None):
        super().__init__(message)
        self.param = param


async def read_audio_form(request):
    if request.content_type != "multipart/form-data":
        raise InvalidForm("multipart/form-data is required")
    if (request.content_length or 0) > MAX_UPLOAD_BYTES:
        raise AudioTooLong("multipart upload exceeds the maximum size")
    reader = await request.multipart()
    form = MultiDict()
    upload = None
    total = 0
    parts = 0
    async for part in reader:
        parts += 1
        if not isinstance(part, BodyPartReader) or parts > 16:
            raise InvalidForm("invalid multipart part")
        name = part.name
        if name not in FORM_FIELDS:
            raise InvalidForm("unsupported multipart field", name)
        if (name == "file" and upload is not None) or (
            name in form and name not in ("timestamp_granularities[]", "timestamp_granularities")
        ):
            raise InvalidForm("duplicate multipart field", name)
        if part.headers.get("Content-Encoding", "identity").lower() != "identity" or (
            part.headers.get("Content-Transfer-Encoding", "binary").lower() not in ("binary", "8bit")
        ):
            raise InvalidForm("encoded multipart parts are not supported", name)
        data = bytearray()
        while chunk := await part.read_chunk(65536):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise AudioTooLong("multipart upload exceeds the maximum size")
            if name != "file" and len(data) + len(chunk) > 4096:
                raise InvalidForm("multipart field is too long", name)
            data.extend(chunk)
        if name == "file":
            upload = data
        else:
            try:
                form.add(name, data.decode("utf-8"))
            except UnicodeError as error:
                raise InvalidForm("multipart field must be UTF-8", name) from error
    if upload is None:
        raise InvalidForm("file is required", "file")
    return form, upload


async def transcriptions(request):
    runtime = request.app[RUNTIME_KEY]
    try:
        form, upload = await read_audio_form(request)
    except (AudioTooLong, web.HTTPRequestEntityTooLarge):
        return openai_error(413, "multipart upload exceeds the maximum size")
    except InvalidForm as error:
        return openai_error(400, str(error), param=error.param)
    except (ValueError, AssertionError):
        return openai_error(400, "invalid multipart form")

    response_format = form.get("response_format", "json")
    if response_format not in ("json", "text", "verbose_json"):
        return openai_error(400, "response_format must be json, text or verbose_json",
                            param="response_format")
    if form.get("model", "") not in ("", runtime.model_name, "whisper-1"):
        return openai_error(400, "model must be reazonspeech-k2-v2 or the whisper-1 compatibility alias",
                            param="model")
    if form.get("language", "") not in ("", "ja"):
        return openai_error(400, "only Japanese (language=ja) is supported", param="language")
    if form.get("prompt", "") != "":
        return openai_error(400, "prompt is not supported", param="prompt")
    if form.get("stream", "false") not in ("", "false"):
        return openai_error(400, "streaming file transcription is not supported", param="stream")
    if form.get("temperature", "0") not in ("", "0", "0.0"):
        return openai_error(400, "only the default temperature is supported", param="temperature")
    timestamps = form.getall("timestamp_granularities[]", []) + form.getall("timestamp_granularities", [])
    if timestamps and (timestamps != ["segment"] or response_format != "verbose_json"):
        param = "timestamp_granularities[]" if "timestamp_granularities[]" in form else "timestamp_granularities"
        return openai_error(400, "only segment timestamps with verbose_json are supported", param=param)
    for param in ("chunking_strategy", "include[]", "include"):
        if param in form:
            return openai_error(400, "chunking_strategy and include are not supported", param=param)
    try:
        samples = await decode_audio(upload)
    except AudioTooLong as error:
        return openai_error(413, str(error))
    except DecodeTimedOut as error:
        return openai_error(504, str(error))
    except DecoderUnavailable as error:
        return openai_error(503, str(error))
    except ValueError as error:
        return openai_error(400, str(error))

    try:
        speech_segments = await asyncio.to_thread(
            lambda: split_speech(runtime.create_segmenter(), samples)
        )
    except Exception:
        logger.warning("file speech segmentation failed")
        return openai_error(500, "transcription failed")

    segments = []
    for speech, start, end in speech_segments:
        try:
            text = (await runtime.transcribe(speech)).strip()
        except Exception:
            logger.warning("file transcription failed")
            return openai_error(500, "transcription failed")
        if text:
            segments.append(
                {"id": len(segments), "start": round(start, 3), "end": round(end, 3), "text": text}
            )
    text = "".join(segment["text"] for segment in segments)
    logger.info("file transcription completed segments=%d", len(segments))

    if response_format == "text":
        return web.Response(text=text)
    if response_format == "verbose_json":
        return web.json_response(
            {
                "task": "transcribe",
                "language": "japanese",
                "duration": round(len(samples) / 16000, 3),
                "text": text,
                "segments": segments,
            }
        )
    return web.json_response({"text": text})


async def realtime_websocket(request):
    return await realtime(request, request.app[RUNTIME_KEY])


def create_app(
    runtime,
    *,
    api_key="",
    max_ws_connections=16,
    max_file_requests=4,
    file_timeout_seconds=Settings.file_timeout_seconds,
    ws_init_timeout_seconds=Settings.ws_init_timeout_seconds,
):
    if not isfinite(ws_init_timeout_seconds) or ws_init_timeout_seconds <= 0:
        raise ValueError("STT_WS_INIT_TIMEOUT_SECONDS must be finite and positive")
    middlewares = [bearer_middleware(api_key)] if api_key else []
    middlewares.append(capacity_middleware(max_ws_connections, max_file_requests, file_timeout_seconds))
    app = web.Application(client_max_size=MAX_UPLOAD_BYTES, middlewares=middlewares)
    app[RUNTIME_KEY] = runtime
    app[WS_INIT_TIMEOUT_KEY] = ws_init_timeout_seconds
    app.router.add_get("/health", health)
    add_model_routes(app, runtime.model_name)
    app.router.add_post("/v1/audio/transcriptions", transcriptions)
    app.router.add_get("/", websocket)
    app.router.add_get("/ws", websocket)
    app.router.add_get("/v1/realtime", realtime_websocket)
    return app
