"""Transcription-only subset of the Realtime WebSocket protocol (not WebRTC)."""

import asyncio
import base64
import binascii
import json
from uuid import uuid4

import numpy as np
from aiohttp import WSMsgType, web

from .vad import split_speech

FORMAT = {"type": "audio/pcm", "rate": 24000}
MAX_EVENT_BYTES = 1024 * 1024
MAX_TURN_BYTES = 30 * 24000 * 2
TRANSCRIPT = "conversation.item.input_audio_transcription."


def _id(prefix):
    return prefix + "_" + uuid4().hex


class InvalidEvent(Exception):
    def __init__(self, param, message):
        self.param = param
        super().__init__(message)


def _object(value, allowed, name):
    if not isinstance(value, dict) or value.keys() - allowed:
        raise InvalidEvent(name, f"Expected {name} object with supported fields only")
    return value


def _parse_update(session, model, vad):
    _object(session, {"type", "audio"}, "session")
    if session.get("type") != "transcription":
        raise InvalidEvent("session.type", "Only transcription sessions are supported")
    audio = _object(session.get("audio", {}), {"input"}, "session.audio")
    config = _object(
        audio.get("input", {}), {"format", "transcription", "turn_detection"}, "session.audio.input"
    )
    if config.get("format", FORMAT) != FORMAT:
        raise InvalidEvent("session.audio.input.format", "Expected mono 24 kHz audio/pcm")
    transcription = _object(
        config.get("transcription", {}), {"model", "language"}, "session.audio.input.transcription"
    )
    if transcription.get("model", model) != model or transcription.get("language", "ja") != "ja":
        raise InvalidEvent("session.audio.input.transcription", "Expected the loaded Japanese model")
    detection = config.get("turn_detection", vad)
    if detection is not None and detection != {"type": "server_vad"}:
        raise InvalidEvent("session.audio.input.turn_detection", "Use null or server_vad without options")
    return detection


def _pcm16(data):
    """Convert complete 3-sample groups, or a final partial group, from 24 to 16 kHz."""
    samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
    # A 3:2 area average. The caller carries any incomplete group across messages.
    out = np.empty((len(samples) * 2 + 2) // 3, dtype=np.float32)
    groups = len(samples) // 3
    if groups:
        a, b, c = samples[: groups * 3].reshape(-1, 3).T
        out[: groups * 2 : 2] = (2 * a + b) / 3
        out[1 : groups * 2 : 2] = (b + 2 * c) / 3
    tail = samples[groups * 3 :]
    if len(tail):
        out[groups * 2] = (2 * tail[0] + tail[-1]) / 3
        if len(tail) == 2:
            out[-1] = tail[-1]
    return out


class _Session:
    def __init__(self, socket, runtime):
        self.socket = socket
        self.runtime = runtime
        self.id = _id("sess")
        self.previous = None
        self.detection = None
        self.segmenter = None
        self.buffer = bytearray()

    async def send(self, kind, **fields):
        await self.socket.send_json({"type": kind, "event_id": _id("event"), **fields})

    async def announce(self, kind):
        config = {
            "format": FORMAT,
            "transcription": {"model": self.runtime.model_name, "language": "ja"},
            "turn_detection": self.detection,
        }
        await self.send(kind, session={
            "id": self.id, "object": "realtime.transcription_session",
            "type": "transcription", "audio": {"input": config},
        })

    async def finish(self, speech, *, split=False):
        item = _id("item")
        await self.send("input_audio_buffer.committed", item_id=item, previous_item_id=self.previous)
        message = {
            "id": item, "type": "message", "role": "user", "status": "completed",
            "content": [{"type": "input_audio"}],
        }
        await self.send("conversation.item.added", item=message, previous_item_id=self.previous)
        await self.send("conversation.item.done", item=message, previous_item_id=self.previous)
        self.previous = item
        try:
            if split:
                segments = await asyncio.to_thread(
                    lambda: split_speech(self.runtime.create_segmenter(), speech)
                )
                chunks = (segment[0] for segment in segments)
            else:
                chunks = (speech,)
            parts = []
            for chunk in chunks:
                parts.append((await self.runtime.transcribe(chunk)).strip())
            transcript = "".join(parts)
        except Exception:
            await self.send(
                TRANSCRIPT + "failed", item_id=item, content_index=0,
                error={"type": "server_error", "code": "transcription_failed",
                       "message": "Transcription failed", "param": None},
            )
            return
        await self.send(
            TRANSCRIPT + "completed", item_id=item, content_index=0, transcript=transcript,
            usage={"type": "duration", "seconds": len(speech) / 16000},
        )

    def clear(self):
        self.buffer.clear()
        self.segmenter = None

    async def append(self, value):
        if not isinstance(value, str):
            raise InvalidEvent("audio", "Expected base64 audio")
        try:
            raw = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError):
            raise InvalidEvent("audio", "Invalid base64 audio") from None
        if not raw or len(raw) % 2:
            raise InvalidEvent("audio", "Expected whole, nonempty PCM16 samples")
        if len(self.buffer) + len(raw) > MAX_TURN_BYTES:
            self.clear()
            raise InvalidEvent("audio", "Audio buffer exceeded 30 seconds and was cleared")
        self.buffer.extend(raw)
        if self.detection:
            if self.segmenter is None:
                self.segmenter = self.runtime.create_segmenter()
            size = len(self.buffer) // 6 * 6
            if size:
                samples = _pcm16(self.buffer[:size])
                del self.buffer[:size]
                for speech, _, _ in await asyncio.to_thread(self.segmenter.accept, samples):
                    await self.finish(speech)

    async def commit(self):
        if self.segmenter is not None:
            segmenter, self.segmenter = self.segmenter, None
            segments = []
            if self.buffer:
                segments = await asyncio.to_thread(segmenter.accept, _pcm16(self.buffer))
            self.buffer.clear()
            segments.extend(await asyncio.to_thread(segmenter.flush))
            if not segments:
                raise InvalidEvent("audio", "No pending speech to commit")
            for speech, _, _ in segments:
                await self.finish(speech)
        elif self.buffer:
            samples = _pcm16(self.buffer)
            self.buffer.clear()
            await self.finish(samples, split=True)
        else:
            raise InvalidEvent("audio", "No pending audio to commit")

    async def dispatch(self, event):
        if not isinstance(event, dict):
            raise InvalidEvent("event", "Expected a JSON object")
        kind = event.get("type")
        allowed = {"type", "event_id"}
        if kind == "session.update":
            _object(event, allowed | {"session"}, "event")
            detection = _parse_update(event.get("session"), self.runtime.model_name, self.detection)
            if detection != self.detection and (self.buffer or self.segmenter is not None):
                raise InvalidEvent("session", "Commit or clear buffered audio before changing modes")
            self.detection = detection
            await self.announce("session.updated")
        elif kind == "input_audio_buffer.append":
            _object(event, allowed | {"audio"}, "event")
            await self.append(event.get("audio"))
        elif kind == "input_audio_buffer.clear":
            _object(event, allowed, "event")
            self.clear()
            await self.send("input_audio_buffer.cleared")
        elif kind == "input_audio_buffer.commit":
            _object(event, allowed, "event")
            await self.commit()
        else:
            raise InvalidEvent("type", "Unsupported transcription event")


async def realtime(request, runtime):
    """Register via the same auth and connection admission middleware as legacy WS."""
    if list(request.query.items()) != [("intent", "transcription")]:
        return web.json_response(
            {"error": {"type": "invalid_request_error", "code": "invalid_intent",
                       "message": "Use ?intent=transcription only", "param": "intent"}},
            status=400,
        )
    socket = web.WebSocketResponse(heartbeat=30, max_msg_size=MAX_EVENT_BYTES)
    await socket.prepare(request)
    session = _Session(socket, runtime)
    try:
        await session.announce("session.created")
        async for message in socket:
            event_id = None
            if message.type == WSMsgType.ERROR:
                break
            try:
                if message.type != WSMsgType.TEXT:
                    raise InvalidEvent("event", "Expected a JSON text event")
                try:
                    event = json.loads(message.data)
                except (ValueError, RecursionError):
                    raise InvalidEvent("event", "Invalid JSON event") from None
                if isinstance(event, dict) and "event_id" in event:
                    if not isinstance(event["event_id"], str) or not 1 <= len(event["event_id"]) <= 128:
                        raise InvalidEvent("event_id", "Expected a short event ID")
                    event_id = event["event_id"]
                await session.dispatch(event)
            except InvalidEvent as error:
                await session.send(
                    "error",
                    error={"type": "invalid_request_error", "code": "invalid_event", "param": error.param,
                           "message": str(error), "event_id": event_id},
                )
            except ConnectionError:
                break
            except Exception:
                session.clear()
                await session.send(
                    "error", error={"type": "server_error", "code": "audio_processing_failed",
                                    "message": "Audio processing failed", "event_id": event_id, "param": None},
                )
    finally:
        session.clear()
    return socket
