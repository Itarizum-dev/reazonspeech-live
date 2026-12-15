import asyncio
import threading
import unittest

from reazonspeech_server.config import Settings
from reazonspeech_server.runtime import ReazonRuntime


class RuntimeCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_client_does_not_unlock_running_asr_thread(self):
        runtime = ReazonRuntime(Settings(), recognizer=None, sherpa_onnx=None)
        first_started = threading.Event()
        first_release = threading.Event()
        second_started = threading.Event()

        def recognize(samples):
            if samples[0] == 1:
                first_started.set()
                if not first_release.wait(5):
                    raise TimeoutError("test failed to release the first ASR invocation")
                return "one"
            second_started.set()
            return "two"

        runtime._transcribe = recognize
        first = asyncio.create_task(runtime.transcribe([1]))
        second = None
        try:
            self.assertTrue(await asyncio.to_thread(first_started.wait, 3))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertTrue(runtime.inference_lock.locked())
            second = asyncio.create_task(runtime.transcribe([2]))
            await asyncio.sleep(0)
            self.assertFalse(second_started.is_set())
        finally:
            first_release.set()
            if second is not None:
                self.assertEqual(await asyncio.wait_for(second, timeout=3), "two")
        self.assertTrue(second_started.is_set())
        self.assertFalse(runtime.inference_lock.locked())

    async def test_runtime_returns_error_and_releases_lock_for_next_request(self):
        runtime = ReazonRuntime(Settings(), recognizer=None, sherpa_onnx=None)

        def recognize(samples):
            if samples[0] == 1:
                raise RuntimeError("fixture inference failed")
            return "two"

        runtime._transcribe = recognize
        with self.assertRaises(RuntimeError):
            await runtime.transcribe([1])
        self.assertFalse(runtime.inference_lock.locked())
        self.assertEqual(await asyncio.wait_for(runtime.transcribe([2]), timeout=3), "two")
