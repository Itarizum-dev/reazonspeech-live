import asyncio
import json
import logging

import numpy as np
from aiohttp import WSMsgType, web

from .audio import AudioTooLong, DecoderUnavailable, DecodeTimedOut, MAX_UPLOAD_BYTES, decode_audio

logger = logging.getLogger(__name__)
RUNTIME_KEY = web.AppKey("runtime")


async def health(request):
    return web.json_response({"status": "ok", "model": request.app[RUNTIME_KEY].model_name})


async def websocket(request):
    runtime = request.app[RUNTIME_KEY]
    socket = web.WebSocketResponse(heartbeat=30)
    await socket.prepare(request)
    uid = ""
    try:
        first = await socket.receive()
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
        logger.info("client connected uid=%s", uid)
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
                    logger.info("speech detected uid=%s samples=%d", uid, len(speech))
                    try:
                        text = (await runtime.transcribe(speech)).strip()
                    except Exception:
                        logger.exception("transcription failed uid=%s", uid)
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
                        logger.info("transcription completed uid=%s", uid)
            elif message.type == WSMsgType.ERROR:
                logger.warning("websocket error uid=%s error=%s", uid, socket.exception())
                break
    except (ConnectionError, asyncio.CancelledError):
        raise
    finally:
        logger.info("client disconnected uid=%s", uid)
    return socket


def split_speech(segmenter, samples):
    return segmenter.accept(samples) + segmenter.flush()


def openai_error(status, message):
    return web.json_response(
        {"error": {"message": message, "type": "invalid_request_error"}}, status=status
    )


async def transcriptions(request):
    runtime = request.app[RUNTIME_KEY]
    try:
        form = await request.post()
    except web.HTTPRequestEntityTooLarge:
        return openai_error(413, "audio file exceeds the maximum upload size")
    except (ValueError, AssertionError):
        return openai_error(400, "invalid multipart form")
    upload = form.get("file")
    if not isinstance(upload, web.FileField):
        return openai_error(400, "file is required")
    response_format = form.get("response_format", "json")
    if response_format not in ("json", "text", "verbose_json"):
        return openai_error(400, "response_format must be json, text or verbose_json")
    if form.get("model", "") not in ("", runtime.model_name, "whisper-1"):
        return openai_error(400, "model must be reazonspeech-k2-v2 or the whisper-1 compatibility alias")
    if form.get("language", "") not in ("", "ja"):
        return openai_error(400, "only Japanese (language=ja) is supported")
    if form.get("prompt", "") != "":
        return openai_error(400, "prompt is not supported")
    if form.get("stream", "false") not in ("", "false"):
        return openai_error(400, "streaming file transcription is not supported")
    if form.get("temperature", "0") not in ("", "0", "0.0"):
        return openai_error(400, "only the default temperature is supported")
    timestamps = form.getall("timestamp_granularities[]", []) + form.getall("timestamp_granularities", [])
    if timestamps and (timestamps != ["segment"] or response_format != "verbose_json"):
        return openai_error(400, "only segment timestamps with verbose_json are supported")
    if "chunking_strategy" in form or "include[]" in form or "include" in form:
        return openai_error(400, "chunking_strategy and include are not supported")
    try:
        samples = await decode_audio(await asyncio.to_thread(upload.file.read, MAX_UPLOAD_BYTES + 1))
    except AudioTooLong as error:
        return openai_error(413, str(error))
    except DecodeTimedOut as error:
        return openai_error(504, str(error))
    except DecoderUnavailable as error:
        return openai_error(503, str(error))
    except ValueError as error:
        return openai_error(400, str(error))

    segments = []
    for speech, start, end in await asyncio.to_thread(split_speech, runtime.create_segmenter(), samples):
        try:
            text = (await runtime.transcribe(speech)).strip()
        except Exception:
            logger.exception("file transcription failed")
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


def create_app(runtime):
    app = web.Application(client_max_size=MAX_UPLOAD_BYTES)
    app[RUNTIME_KEY] = runtime
    app.router.add_get("/health", health)
    app.router.add_post("/v1/audio/transcriptions", transcriptions)
    app.router.add_get("/", websocket)
    app.router.add_get("/ws", websocket)
    return app
