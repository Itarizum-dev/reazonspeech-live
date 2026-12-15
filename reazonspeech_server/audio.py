"""Decode uploaded audio without involving the legacy PCM WebSocket."""
import asyncio
import io
import shutil
import wave

import numpy as np

SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 30 * 60
DECODE_TIMEOUT_SECONDS = 45
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
WAV_SAMPLE_TYPES = {1: ("u1", 128, 128), 2: ("<i2", 0, 32768), 4: ("<i4", 0, 2**31)}
# Only local media containers; no playlists, manifests, or external protocols.
DEMUXERS = "wav,matroska,webm,mp3,mov,mp4,m4a,3gp,3g2,mj2,aac,ogg,flac"


class AudioTooLong(ValueError):
    pass


class DecodeTimedOut(ValueError):
    pass


class DecoderUnavailable(RuntimeError):
    pass


def decode_wav(data):
    try:
        with wave.open(io.BytesIO(data)) as wav:
            width, channels, rate = wav.getsampwidth(), wav.getnchannels(), wav.getframerate()
            count = wav.getnframes()
            if width not in WAV_SAMPLE_TYPES:
                raise ValueError("only 8/16/32-bit PCM WAV is supported")
            if not 0 < rate <= 384000 or not 0 < channels <= 32 or not count:
                raise ValueError("empty or invalid WAV audio")
            if count > rate * MAX_AUDIO_SECONDS:
                raise AudioTooLong("decoded audio exceeds the maximum duration")
            frames = wav.readframes(count)
            if len(frames) != count * width * channels:
                raise ValueError("incomplete PCM WAV frames")
    except (wave.Error, EOFError) as error:
        raise ValueError("invalid PCM WAV audio") from error
    dtype, offset, scale = WAV_SAMPLE_TYPES[width]
    samples = (np.frombuffer(frames, dtype=dtype).astype(np.float32) - offset) / scale
    samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        # Preserve existing PCM WAV interpolation and duration semantics.
        positions = np.arange(0, len(samples), rate / SAMPLE_RATE)
        samples = np.interp(positions, np.arange(len(samples)), samples)
    return samples.astype(np.float32)


async def _decode_compressed(data):
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise DecoderUnavailable("FFmpeg is required to decode this format")
    process = await asyncio.create_subprocess_exec(
        executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
        "-protocol_whitelist", "pipe,cache", "-format_whitelist", DEMUXERS,
        # Seek within a bounded uploaded stream, including MP4 with trailing metadata.
        "-read_ahead_limit", str(MAX_UPLOAD_BYTES), "-i", "cache:pipe:0", "-map", "0:a:0", "-threads", "1", "-ac", "1",
        "-ar", str(SAMPLE_RATE), "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    async def send():
        try:
            for start in range(0, len(data), 65536):
                process.stdin.write(data[start:start + 65536])
                await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            process.stdin.close()

    writer = asyncio.create_task(send())
    output = bytearray()
    try:
        async with asyncio.timeout(DECODE_TIMEOUT_SECONDS):
            while chunk := await process.stdout.read(65536):
                if len(output) + len(chunk) > MAX_AUDIO_SECONDS * SAMPLE_RATE * 4:
                    raise AudioTooLong("decoded audio exceeds the maximum duration")
                output.extend(chunk)
            code = await process.wait()
            await writer
    except TimeoutError as error:
        raise DecodeTimedOut("audio decoding timed out") from error
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            # Drain the pipe concurrently with process exit, even if output had hit the limit.
            await asyncio.gather(process.stdout.read(), process.wait())
        if not writer.done():
            writer.cancel()
        await asyncio.gather(writer, return_exceptions=True)
    if code or not output or len(output) % 4:
        raise ValueError("invalid, empty or unsupported audio")
    samples = np.frombuffer(output, dtype="<f4")
    if not np.isfinite(samples).all():
        raise ValueError("decoded audio contains invalid samples")
    return samples.astype(np.float32, copy=False)


async def decode_audio(data):
    if not data:
        raise ValueError("audio file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise AudioTooLong("audio file exceeds the maximum upload size")
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return await asyncio.to_thread(decode_wav, data)
    return await _decode_compressed(data)
