import asyncio
import base64
import io
import os
import threading
import unittest
import wave
from unittest.mock import patch

import aiohttp
import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from reazonspeech_server.app import create_app
from reazonspeech_server.config import Settings
from reazonspeech_server.runtime import ReazonRuntime


class Segmenter:
    def accept(self, samples):
        return [(samples, 0, 1)]

    def flush(self):
        return []


class FakeRuntime:
    model_name = "reazonspeech-k2-v2"

    def __init__(self, *, gate=False):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        if not gate:
            self.release.set()

    def create_segmenter(self):
        return Segmenter()

    async def transcribe(self, samples):
        self.started.set()
        await self.release.wait()
        return "日本語"


def audio_form(pcm=bytes(32)):
    payload = io.BytesIO()
    with wave.open(payload, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(pcm)
    form = aiohttp.FormData()
    form.add_field("file", payload.getvalue(), filename="sample.wav")
    form.add_field("model", "reazonspeech-k2-v2")
    return form


class SharedApiTests(unittest.IsolatedAsyncioTestCase):
    def test_environment_config_does_not_repr_key(self):
        with patch.dict(
            os.environ,
            {
                "STT_API_KEY": "example-secret",
                "STT_MAX_WS_CONNECTIONS": "2",
                "STT_MAX_FILE_REQUESTS": "3",
            },
        ):
            settings = Settings.from_env()
        self.assertEqual(settings.api_key, "example-secret")
        self.assertNotIn("example-secret", repr(settings))
        self.assertEqual((settings.max_ws_connections, settings.max_file_requests), (2, 3))
        for variables in [
            {"STT_API_KEY": "invalid key"},
            {"STT_MAX_WS_CONNECTIONS": "0"},
            {"STT_MAX_FILE_REQUESTS": "-1"},
        ]:
            with self.subTest(variables=variables), patch.dict(os.environ, variables):
                with self.assertRaises(ValueError):
                    Settings.from_env()

    async def test_list_and_retrieve_return_only_current_model(self):
        async with TestClient(TestServer(create_app(FakeRuntime()))) as client:
            response = await client.get("/v1/models")
            self.assertEqual(response.status, 200)
            body = await response.json()
            self.assertEqual(body["object"], "list")
            self.assertEqual(len(body["data"]), 1)
            model = body["data"][0]
            self.assertEqual(model["id"], FakeRuntime.model_name)
            self.assertEqual(model["object"], "model")
            response = await client.get(f"/v1/models/{FakeRuntime.model_name}")
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), model)
            response = await client.get("/v1/models/whisper-1")
            self.assertEqual(response.status, 404)
            self.assertEqual((await response.json())["error"]["code"], "model_not_found")

    async def test_bearer_auth_is_optional_and_covers_rest_and_ws(self):
        runtime = FakeRuntime()
        headers = {"Authorization": "Bearer example-secret"}
        async with TestClient(TestServer(create_app(runtime, api_key="example-secret"))) as client:
            health = await client.get("/health")
            self.assertEqual(health.status, 200)
            for path in ("/v1/models", "/v1/models?api_key=example-secret"):
                response = await client.get(path)
                self.assertEqual(response.status, 401)
                self.assertEqual(response.headers["WWW-Authenticate"], "Bearer")
                body = (await response.json())["error"]
                self.assertEqual(body["type"], "authentication_error")
                self.assertNotIn("example-secret", str(body))
            response = await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
            self.assertEqual(response.status, 401)
            response = await client.get(
                "/v1/models", headers=[("Authorization", "Bearer example-secret"), ("Authorization", "Bearer wrong")]
            )
            self.assertEqual(response.status, 401)
            response = await client.get("/v1/models", headers=headers)
            self.assertEqual(response.status, 200)
            response = await client.post("/v1/audio/transcriptions", data=audio_form())
            self.assertEqual(response.status, 401)
            response = await client.post("/v1/audio/transcriptions", data=audio_form(), headers=headers)
            self.assertEqual(response.status, 200)
            for path in ("/", "/ws"):
                with self.assertRaises(aiohttp.WSServerHandshakeError) as error:
                    await client.ws_connect(path)
                self.assertEqual(error.exception.status, 401)
                async with client.ws_connect(path, headers=headers) as ws:
                    await ws.send_json({"uid": "fixture"})
                    self.assertEqual((await ws.receive_json())["message"], "SERVER_READY")

    async def test_shared_ws_limit_rejects_excess_without_borrowing_rest_capacity(self):
        async with TestClient(TestServer(create_app(FakeRuntime(), max_ws_connections=1))) as client:
            async with client.ws_connect("/") as first:
                await first.send_json({"uid": "fixture-one"})
                self.assertEqual((await first.receive_json())["message"], "SERVER_READY")
                with self.assertRaises(aiohttp.WSServerHandshakeError) as error:
                    await client.ws_connect("/ws")
                self.assertEqual(error.exception.status, 429)
                self.assertEqual(error.exception.headers["Retry-After"], "1")
                response = await client.post("/v1/audio/transcriptions", data=audio_form())
                self.assertEqual(response.status, 200)
            async with client.ws_connect("/ws") as next_ws:
                await next_ws.send_json({"uid": "fixture-two"})
                self.assertEqual((await next_ws.receive_json())["message"], "SERVER_READY")

    async def test_file_limit_rejects_excess_and_releases_completed_slot(self):
        runtime = FakeRuntime(gate=True)
        async with TestClient(TestServer(create_app(runtime, max_file_requests=1))) as client:
            first = asyncio.create_task(client.post("/v1/audio/transcriptions", data=audio_form()))
            try:
                await asyncio.wait_for(runtime.started.wait(), timeout=3)
                response = await client.post("/v1/audio/transcriptions", data=audio_form())
                self.assertEqual(response.status, 429)
                self.assertEqual((await response.json())["error"]["code"], "server_busy")
            finally:
                runtime.release.set()
                response = await first
                self.assertEqual(response.status, 200)
                await response.read()
            response = await client.post("/v1/audio/transcriptions", data=audio_form())
            self.assertEqual(response.status, 200)

    async def test_file_deadline_returns_504_and_releases_slot(self):
        runtime = FakeRuntime(gate=True)
        app = create_app(runtime, max_file_requests=1, file_timeout_seconds=0.1)
        async with TestClient(TestServer(app)) as client:
            future = asyncio.create_task(client.post("/v1/audio/transcriptions", data=audio_form()))
            await asyncio.wait_for(runtime.started.wait(), timeout=3)
            async with await asyncio.wait_for(future, timeout=3) as response:
                self.assertEqual(response.status, 504)
                self.assertEqual(response.headers.get("Connection"), "close")
                error = (await response.json())["error"]
                self.assertEqual(error["code"], "request_timeout")
            runtime.release.set()
            async with await client.post("/v1/audio/transcriptions", data=audio_form()) as response:
                self.assertEqual(response.status, 200)

    async def test_legacy_init_deadline_closes_and_releases_ws_slot(self):
        app = create_app(FakeRuntime(), max_ws_connections=1, ws_init_timeout_seconds=0.1)
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as abandoned:
                closed = await asyncio.wait_for(abandoned.receive(), timeout=3)
                self.assertEqual(closed.type, aiohttp.WSMsgType.CLOSE)
                self.assertEqual(closed.data, 1008)
            async with client.ws_connect("/") as ws:
                await ws.send_json({"uid": "fixture"})
                self.assertEqual((await ws.receive_json())["message"], "SERVER_READY")

    async def test_realtime_and_legacy_share_authenticated_connection_limit(self):
        app = create_app(FakeRuntime(), api_key="test-secret", max_ws_connections=1)
        auth = {"Authorization": "Bearer test-secret"}
        realtime = "/v1/realtime?intent=transcription"
        async with TestClient(TestServer(app)) as client:
            for path in ("/", "/ws", realtime):
                for headers in ({}, {"Authorization": "Bearer wrong"}):
                    with self.subTest(path=path, authenticated=bool(headers)):
                        with self.assertRaises(aiohttp.WSServerHandshakeError) as failure:
                            await client.ws_connect(path, headers=headers)
                        self.assertEqual(failure.exception.status, 401)
            async with client.ws_connect("/ws", headers=auth) as legacy:
                await legacy.send_json({"uid": "fixture"})
                self.assertEqual((await legacy.receive_json())["message"], "SERVER_READY")
                with self.assertRaises(aiohttp.WSServerHandshakeError) as failure:
                    await client.ws_connect(realtime, headers=auth)
                self.assertEqual(failure.exception.status, 429)
                self.assertEqual(failure.exception.headers["Retry-After"], "1")
                async with client.post("/v1/audio/transcriptions", headers=auth, data=audio_form()) as response:
                    self.assertEqual(response.status, 200)
            async with client.ws_connect(realtime, headers=auth) as current:
                self.assertEqual((await current.receive_json())["type"], "session.created")
                with self.assertRaises(aiohttp.WSServerHandshakeError) as failure:
                    await client.ws_connect("/", headers=auth)
                self.assertEqual(failure.exception.status, 429)
            async with client.ws_connect("/", headers=auth) as reopened:
                await reopened.send_json({"uid": "fixture"})
                self.assertEqual((await reopened.receive_json())["message"], "SERVER_READY")

    async def test_authenticated_rest_and_websockets_share_inference_without_mixing_audio(self):
        runtime = ReazonRuntime(Settings(), recognizer=None, sherpa_onnx=None)
        rest_started = threading.Event()
        release_rest = threading.Event()
        websockets_queued = asyncio.Event()
        acquire = runtime.inference_lock.acquire
        waiting = 0
        calls = []
        transcripts = {0.25: "録音ファイル", -0.5: "従来接続", 0.75: "手動確定"}

        async def observe_acquire():
            nonlocal waiting
            if runtime.inference_lock.locked():
                waiting += 1
                if waiting == 2:
                    websockets_queued.set()
            return await acquire()

        def recognize(samples):
            calls.append(tuple(samples))
            if samples[0] == 0.25:
                rest_started.set()
                if not release_rest.wait(10):
                    raise TimeoutError("test failed to release REST inference")
            return transcripts[samples[0]]

        auth = {"Authorization": "Bearer fixture-key"}
        app = create_app(runtime, api_key="fixture-key")
        with (
            patch.object(runtime, "create_segmenter", side_effect=Segmenter),
            patch.object(runtime, "_transcribe", side_effect=recognize),
            patch.object(runtime.inference_lock, "acquire", new=observe_acquire),
        ):
            async with (
                asyncio.timeout(5),
                TestClient(TestServer(app)) as client,
                client.ws_connect("/ws", headers=auth) as legacy,
                client.ws_connect("/v1/realtime?intent=transcription", headers=auth) as realtime,
            ):
                await legacy.send_json({"uid": "fixture-legacy"})
                self.assertEqual((await legacy.receive_json())["message"], "SERVER_READY")
                session = await realtime.receive_json()
                self.assertEqual(session["type"], "session.created")
                self.assertIsNone(session["session"]["audio"]["input"]["turn_detection"])

                wave_samples = np.full(16, 8192, dtype="<i2")
                rest = asyncio.create_task(client.post(
                    "/v1/audio/transcriptions", headers=auth, data=audio_form(wave_samples.tobytes())
                ))
                try:
                    self.assertTrue(await asyncio.to_thread(rest_started.wait, 3))
                    await legacy.send_bytes(np.full(16, -0.5, dtype="<f4").tobytes())
                    pcm = np.full(24, 24576, dtype="<i2")
                    await realtime.send_json({
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(pcm.tobytes()).decode("ascii"),
                    })
                    await realtime.send_json({"type": "input_audio_buffer.commit"})
                    await websockets_queued.wait()
                    self.assertEqual(calls, [(0.25,) * 16])
                    self.assertFalse(rest.done())

                    release_rest.set()
                    async with await rest as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(await response.json(), {"text": "録音ファイル"})
                    result = await legacy.receive_json()
                    self.assertEqual(result["uid"], "fixture-legacy")
                    segment, = result["segments"]
                    self.assertEqual(segment["text"], "従来接続")
                    self.assertIs(segment["completed"], True)
                    committed = await realtime.receive_json()
                    self.assertEqual(committed["type"], "input_audio_buffer.committed")
                    for kind in ("conversation.item.added", "conversation.item.done"):
                        item = await realtime.receive_json()
                        self.assertEqual(item["type"], kind)
                        self.assertEqual(item["item"]["id"], committed["item_id"])
                    result = await realtime.receive_json()
                    self.assertEqual(result["type"], "conversation.item.input_audio_transcription.completed")
                    self.assertEqual(result["item_id"], committed["item_id"])
                    self.assertEqual(result["transcript"], "手動確定")
                    self.assertCountEqual(calls, [(0.25,) * 16, (-0.5,) * 16, (0.75,) * 16])
                finally:
                    release_rest.set()
                    if not rest.done():
                        rest.cancel()
                    await asyncio.gather(rest, return_exceptions=True)
