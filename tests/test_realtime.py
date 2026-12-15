import base64
import unittest
from unittest.mock import patch

import numpy as np
from aiohttp.test_utils import TestClient, TestServer
from aiohttp.client_exceptions import WSServerHandshakeError

from reazonspeech_server.app import create_app


class FakeVAD:
    def __init__(self):
        self.pending = []
        self.split_at = 4

    def accept(self, samples):
        self.pending.extend(samples)
        segments = []
        while len(self.pending) >= self.split_at:
            segments.append((self.pending[:self.split_at], 0.0, self.split_at / 16000))
            del self.pending[:self.split_at]
        return segments

    def flush(self):
        return [(self.pending, 0.0, len(self.pending) / 16000)] if self.pending else []


class Runtime:
    model_name = "reazonspeech-k2-v2"

    def __init__(self):
        self.calls = []
        self.split_at = 4

    def create_segmenter(self):
        vad = FakeVAD()
        vad.split_at = self.split_at
        return vad

    async def transcribe(self, samples):
        self.calls.append(np.array(samples))
        return "日本語"


class RealtimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.runtime = Runtime()
        self.client = TestClient(TestServer(create_app(self.runtime)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    async def receive(self, ws, kind):
        reply = await ws.receive_json(timeout=2)
        self.assertEqual(reply["type"], kind, reply)
        self.assertTrue(reply["event_id"])
        return reply

    async def connect(self, vad=False):
        ws = await self.client.ws_connect("/v1/realtime?intent=transcription")
        ready = await self.receive(ws, "session.created")
        self.assertEqual(ready["session"]["type"], "transcription")
        self.assertEqual(ready["session"]["object"], "realtime.transcription_session")
        config = {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": self.runtime.model_name, "language": "ja"},
            "turn_detection": {"type": "server_vad"} if vad else None,
        }
        await ws.send_json({"type": "session.update", "session": {
            "type": "transcription", "audio": {"input": config}
        }})
        updated = await self.receive(ws, "session.updated")
        self.assertEqual(updated["session"]["id"], ready["session"]["id"])
        self.assertEqual(updated["session"]["audio"]["input"], config)
        return ws

    async def append(self, ws, samples):
        audio = base64.b64encode(np.asarray(samples, dtype="<i2").tobytes()).decode("ascii")
        await ws.send_json({"type": "input_audio_buffer.append", "audio": audio})

    async def result(self, ws, previous=None, failed=False, transcript="日本語"):
        committed = await self.receive(ws, "input_audio_buffer.committed")
        self.assertEqual(committed["previous_item_id"], previous)
        for kind in ("conversation.item.added", "conversation.item.done"):
            item = await self.receive(ws, kind)
            self.assertEqual(item["item"]["id"], committed["item_id"])
            self.assertEqual(item["item"]["content"], [{"type": "input_audio"}])
        suffix = "failed" if failed else "completed"
        event = await self.receive(ws, "conversation.item.input_audio_transcription." + suffix)
        self.assertEqual(event["content_index"], 0)
        self.assertEqual(event["item_id"], committed["item_id"])
        if not failed:
            self.assertEqual(event["transcript"], transcript)
            self.assertEqual(event["usage"]["type"], "duration")
        return event

    async def test_manual_commit_order_and_shared_model(self):
        ws = await self.connect()
        self.runtime.split_at = 1600
        await self.append(ws, [16384] * 800)
        await self.append(ws, [16384] * 1600)
        await ws.send_json({"type": "input_audio_buffer.commit"})
        first = await self.result(ws)
        self.assertAlmostEqual(first["usage"]["seconds"], 0.1)
        np.testing.assert_array_equal(self.runtime.calls[0], np.full(1600, 0.5, dtype=np.float32))
        await self.append(ws, [-32768] * 3)
        await ws.send_json({"type": "input_audio_buffer.commit"})
        second = await self.result(ws, first["item_id"])
        self.assertNotEqual(first["item_id"], second["item_id"])
        np.testing.assert_array_equal(self.runtime.calls[1], [-1, -1])
        await ws.close()

    async def test_manual_commit_combines_speech_segments_in_one_item(self):
        ws = await self.connect()
        # Two completed internal segments plus one flushed tail. They are not
        # independent Realtime turns when public turn detection is disabled.
        await self.append(ws, [8192] * 15)
        with patch.object(self.runtime, "transcribe", side_effect=[" 一 ", " 二 ", " 三 "]):
            await ws.send_json({"type": "input_audio_buffer.commit"})
            item = await self.result(ws, transcript="一二三")
            self.assertAlmostEqual(item["usage"]["seconds"], 10 / 16000)
        await ws.send_json({"type": "input_audio_buffer.commit"})
        await self.receive(ws, "error")
        await ws.close()

    async def test_server_vad_multiple_turns_chunk_carry_and_trailing_flush(self):
        ws = await self.connect(vad=True)
        for size in [1, 2, 4, 6]:
            await self.append(ws, [8192] * size)
        first = await self.result(ws)
        second = await self.result(ws, first["item_id"])
        await ws.send_json({"type": "input_audio_buffer.commit"})
        await self.result(ws, second["item_id"])
        np.testing.assert_array_equal(np.concatenate(self.runtime.calls), np.full(9, 0.25))
        await ws.send_json({"type": "input_audio_buffer.commit"})
        await self.receive(ws, "error")
        await ws.close()

    async def test_mode_change_requires_draining_or_clearing_vad(self):
        ws = await self.connect(vad=True)
        await self.append(ws, [100] * 6)
        await self.result(ws)
        switch = {"type": "session.update", "session": {
            "type": "transcription", "audio": {"input": {"turn_detection": None}},
        }}
        await ws.send_json(switch)
        await self.receive(ws, "error")
        await ws.send_json({"type": "input_audio_buffer.clear"})
        await self.receive(ws, "input_audio_buffer.cleared")
        await ws.send_json(switch)
        self.assertIsNone((await self.receive(ws, "session.updated"))["session"]["audio"]["input"]["turn_detection"])
        await ws.close()

    async def test_clear_disconnect_and_separate_sessions(self):
        a = await self.connect(vad=True)
        b = await self.connect(vad=True)
        await self.append(a, [16384] * 5)
        await self.append(b, [-16384] * 5)
        await a.send_json({"type": "input_audio_buffer.clear"})
        await self.receive(a, "input_audio_buffer.cleared")
        await self.append(a, [1])
        await a.close()
        await self.append(b, [-16384])
        await self.result(b)
        await b.close()
        self.assertEqual(len(self.runtime.calls), 1)
        np.testing.assert_array_equal(self.runtime.calls[0], [-0.5] * 4)

    async def test_invalid_events_and_buffer_limit_are_recoverable(self):
        ws = await self.connect()
        for event in [
            {"type": "response.create"},
            {"type": "input_audio_buffer.append", "audio": "not-base64"},
            {"type": "input_audio_buffer.append", "audio": "YQ=="},
            {"type": "input_audio_buffer.commit"},
            {"type": "session.update", "session": {"type": "realtime"}},
            {"type": "session.update", "session": {"type": "transcription", "audio": {
                "input": {"transcription": {"model": "unloaded"}}}}},
        ]:
            await ws.send_json(dict(event, event_id="client-event"))
            reply = await self.receive(ws, "error")
            self.assertEqual(reply["error"]["event_id"], "client-event")
        with patch("reazonspeech_server.realtime.MAX_TURN_BYTES", 4):
            await self.append(ws, [1, 2, 3])
            await self.receive(ws, "error")
        await ws.send_json({"type": "input_audio_buffer.commit"})
        await self.receive(ws, "error")
        self.assertFalse(self.runtime.calls)
        await self.append(ws, [1, 2, 3])
        await ws.send_json({"type": "input_audio_buffer.commit"})
        await self.result(ws)
        await ws.close()

    async def test_asr_failure_does_not_expose_details(self):
        ws = await self.connect()
        with patch.object(self.runtime, "transcribe", side_effect=RuntimeError("internal trace")):
            await self.append(ws, [10] * 3)
            await ws.send_json({"type": "input_audio_buffer.commit"})
            reply = await self.result(ws, failed=True)
            self.assertNotIn("internal trace", str(reply))
        await ws.close()

    async def test_rejects_conversation_intent_and_url_model(self):
        for path in ["/v1/realtime", "/v1/realtime?intent=transcription&model=other"]:
            with self.assertRaises(WSServerHandshakeError) as error:
                await self.client.ws_connect(path)
            self.assertEqual(error.exception.status, 400)
