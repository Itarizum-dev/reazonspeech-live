import io
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from threading import get_ident
from unittest.mock import patch

import aiohttp
import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from reazonspeech_server.app import create_app
from reazonspeech_server.vad import split_speech


class FakeSegmenter:
    def accept(self, samples):
        self.samples = samples
        return [(samples[:4], 0.5, 1.0)]

    def flush(self):
        return [(self.samples[4:], 1.5, 2.0)]


class FakeRuntime:
    model_name = "reazonspeech-k2-v2"

    def __init__(self):
        self.seen = []

    def create_segmenter(self):
        return FakeSegmenter()

    async def transcribe(self, samples):
        self.seen.append(samples)
        return f"ことば{len(samples)}"


def wav_bytes(samples, rate=16000, channels=1):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return buffer.getvalue()


class TranscriptionsApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.runtime = FakeRuntime()
        self.client = TestClient(TestServer(create_app(self.runtime)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    async def post(self, audio, *, model="whisper-1", **fields):
        form = aiohttp.FormData()
        form.add_field("file", audio, filename="a.wav", content_type="audio/wav")
        form.add_field("model", model)
        for key, value in fields.items():
            form.add_field(key, value)
        return await self.client.post("/v1/audio/transcriptions", data=form)

    async def test_json_joins_segments_including_flushed_tail(self):
        response = await self.post(wav_bytes([16384] * 10))

        self.assertEqual(response.status, 200)
        self.assertEqual(await response.json(), {"text": "ことば4ことば6"})
        np.testing.assert_allclose(self.runtime.seen[0], [0.5] * 4)

    async def test_verbose_json_reports_segments_and_duration(self):
        response = await self.post(wav_bytes([0] * 16000), response_format="verbose_json")

        body = await response.json()
        self.assertEqual(body["duration"], 1.0)
        self.assertEqual(
            body["segments"],
            [
                {"id": 0, "start": 0.5, "end": 1.0, "text": "ことば4"},
                {"id": 1, "start": 1.5, "end": 2.0, "text": "ことば15996"},
            ],
        )

    async def test_text_format_and_stereo_resampled_to_mono_16k(self):
        stereo_8k = np.repeat(np.arange(8000, dtype=np.int16), 2)
        response = await self.post(wav_bytes(stereo_8k, rate=8000, channels=2), response_format="text")

        self.assertEqual(await response.text(), "ことば4ことば15996")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for encoded media fixtures")
    async def test_real_encoded_uploads_use_media_bytes_not_filename(self):
        audio = wav_bytes(np.resize([0, 8192, 0, -8192], 16000))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            source = path / "source.wav"
            source.write_bytes(audio)
            for extension, codec in [
                ("webm", "libopus"), ("mp3", "libmp3lame"), ("m4a", "aac"),
                ("mp4", "aac"), ("ogg", "libopus"), ("flac", "flac"),
            ]:
                with self.subTest(extension=extension):
                    encoded = path / f"audio.{extension}"
                    subprocess.run(
                        ["ffmpeg", "-v", "error", "-i", str(source), "-c:a", codec, str(encoded)],
                        check=True, timeout=10,
                    )
                    # Deliberately mislabeled WAV by the post() helper.
                    response = await self.post(encoded.read_bytes(), response_format="verbose_json")
                    self.assertEqual(response.status, 200, await response.text())
                    result = await response.json()
                    self.assertTrue(result["text"].startswith("ことば"))
                    self.assertAlmostEqual(result["duration"], 1.0, delta=0.08)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for M4A seek test")
    async def test_m4a_media_followed_by_large_offset_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            encoded = Path(temp) / "trailing.m4a"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                 "anoisesrc=d=8:c=pink:r=48000:a=0.2", "-ac", "2",
                 "-c:a", "aac", "-b:a", "256k", str(encoded)],
                check=True, timeout=10,
            )
            data = encoded.read_bytes()
        self.assertGreater(data.rfind(b"moov"), 65536)
        response = await self.post(data, response_format="verbose_json")
        self.assertEqual(response.status, 200, await response.text())
        self.assertAlmostEqual((await response.json())["duration"], 8.0, delta=0.1)

    async def test_browser_style_chunked_multipart_upload(self):
        audio = wav_bytes([8192] * 10)
        payload = (
            b"--speech\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
            b"reazonspeech-k2-v2\r\n--speech\r\n"
            b"Content-Disposition: form-data; name=\"file\"; filename=\"mic.wav\"\r\n"
            b"Content-Type: audio/wav\r\n\r\n" + audio + b"\r\n--speech--\r\n"
        )

        async def chunks():
            for offset in range(0, len(payload), 13):
                yield payload[offset:offset + 13]

        response = await self.client.post(
            "/v1/audio/transcriptions", data=chunks(),
            headers={"Content-Type": "multipart/form-data; boundary=speech"},
        )
        self.assertEqual(response.status, 200, await response.text())
        self.assertEqual(await response.json(), {"text": "ことば4ことば6"})

    async def test_chunked_aggregate_upload_limit_and_unknown_fields(self):
        response = await self.post(wav_bytes([0] * 10), **{"known_speaker_names[]": "a"})
        self.assertEqual(response.status, 400)
        self.assertEqual((await response.json())["error"]["param"], "known_speaker_names[]")
        with patch("reazonspeech_server.app.MAX_UPLOAD_BYTES", 200):
            form = aiohttp.FormData()
            form.add_field("language", "ja")
            form.add_field("prompt", "a" * 150)
            form.add_field("file", wav_bytes([0] * 10), filename="audio.wav")
            response = await self.client.post("/v1/audio/transcriptions", data=form, chunked=True)
        self.assertEqual(response.status, 413)
        self.assertEqual(self.runtime.seen, [])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for timeout test")
    async def test_decode_timeout_has_json_error(self):
        with patch("reazonspeech_server.audio.DECODE_TIMEOUT_SECONDS", 0):
            response = await self.post(b"ID3 timed out")
        self.assertEqual(response.status, 504)
        self.assertIn("timed out", (await response.json())["error"]["message"])

    async def test_supported_and_unsupported_options(self):
        audio = wav_bytes([0] * 10)
        response = await self.post(audio, language="ja", response_format="verbose_json",
                                   **{"timestamp_granularities[]": "segment"})
        self.assertEqual(response.status, 200)
        for param, value in (
            ("response_format", "srt"),
            ("model", "unavailable"),
            ("language", "en"),
            ("prompt", "hint"),
            ("stream", "true"),
            ("temperature", "0.2"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities", "segment"),
            ("chunking_strategy", "auto"),
            ("include[]", "logprobs"),
            ("include", "logprobs"),
        ):
            with self.subTest(param=param):
                response = await self.post(audio, **{param: value})
                self.assertEqual(response.status, 400)
                error = (await response.json())["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertEqual(error["param"], param)

    async def test_vad_failures_return_sanitized_json(self):
        audio = wav_bytes([8192] * 10)
        detail = "synthetic input details"
        for target in (
            patch.object(self.runtime, "create_segmenter", side_effect=RuntimeError(detail)),
            patch.object(FakeSegmenter, "accept", side_effect=RuntimeError(detail)),
        ):
            with self.subTest(target=target.attribute):
                with target, self.assertLogs(level="WARNING") as logs:
                    response = await self.post(audio)
                self.assertEqual(response.status, 500)
                self.assertEqual(
                    await response.json(),
                    {"error": {
                        "message": "transcription failed",
                        "type": "server_error",
                        "code": None,
                        "param": None,
                    }},
                )
                self.assertNotIn(detail, "\n".join(logs.output))
        self.assertEqual(self.runtime.seen, [])

    async def test_vad_is_created_and_runs_on_the_same_worker_thread(self):
        threads = {}

        def create_segmenter():
            threads["factory"] = get_ident()
            return FakeSegmenter()

        def split_on_worker(segmenter, samples):
            threads["split"] = get_ident()
            return split_speech(segmenter, samples)

        with (
            patch.object(self.runtime, "create_segmenter", side_effect=create_segmenter),
            patch("reazonspeech_server.app.split_speech", side_effect=split_on_worker),
        ):
            response = await self.post(wav_bytes([8192] * 10))

        self.assertEqual(response.status, 200)
        self.assertEqual(threads["factory"], threads["split"])
        self.assertNotEqual(threads["factory"], get_ident())

    async def test_empty_truncated_and_long_pcm_are_rejected(self):
        for audio in (b"", wav_bytes([0] * 10)[:-1]):
            response = await self.post(audio)
            self.assertEqual(response.status, 400)
        with patch("reazonspeech_server.audio.MAX_AUDIO_SECONDS", 1):
            response = await self.post(wav_bytes([0] * 16001))
        self.assertEqual(response.status, 413)
        self.assertEqual(self.runtime.seen, [])

    async def test_rejects_non_wav_and_missing_file(self):
        response = await self.post(b"ID3 not a wav")
        self.assertEqual(response.status, 400)
        self.assertIn("message", (await response.json())["error"])

        response = await self.client.post("/v1/audio/transcriptions", data={"model": "x"})
        self.assertEqual(response.status, 400)


if __name__ == "__main__":
    unittest.main()
