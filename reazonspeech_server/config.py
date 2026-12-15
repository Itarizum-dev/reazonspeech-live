from dataclasses import dataclass, field
import os
from math import isfinite

from .api_contract import validate_api_key


@dataclass(frozen=True)
class Settings:
    host: str = "0.0.0.0"
    port: int = 9090
    vad_threshold: float = 0.5
    vad_min_speech_ms: int = 250
    vad_min_silence_ms: int = 500
    vad_max_speech_seconds: int = 30
    vad_model: str = "/models/silero_vad.onnx"
    model_precision: str = "int8"
    num_threads: int = 2
    api_key: str = field(default="", repr=False)
    max_ws_connections: int = 16
    max_file_requests: int = 4
    file_timeout_seconds: float = 180
    ws_init_timeout_seconds: float = 30

    @classmethod
    def from_env(cls):
        settings = cls(
            host=os.getenv("HOST", cls.host),
            port=int(os.getenv("PORT", cls.port)),
            vad_threshold=float(os.getenv("VAD_THRESHOLD", cls.vad_threshold)),
            vad_min_speech_ms=int(os.getenv("VAD_MIN_SPEECH_MS", cls.vad_min_speech_ms)),
            vad_min_silence_ms=int(os.getenv("VAD_MIN_SILENCE_MS", cls.vad_min_silence_ms)),
            vad_max_speech_seconds=int(os.getenv("VAD_MAX_SPEECH_SECONDS", cls.vad_max_speech_seconds)),
            vad_model=os.getenv("VAD_MODEL", cls.vad_model),
            model_precision=os.getenv("MODEL_PRECISION", cls.model_precision),
            num_threads=int(os.getenv("NUM_THREADS", cls.num_threads)),
            api_key=os.getenv("STT_API_KEY", ""),
            max_ws_connections=int(os.getenv("STT_MAX_WS_CONNECTIONS", cls.max_ws_connections)),
            max_file_requests=int(os.getenv("STT_MAX_FILE_REQUESTS", cls.max_file_requests)),
            file_timeout_seconds=float(os.getenv("STT_FILE_TIMEOUT_SECONDS", cls.file_timeout_seconds)),
            ws_init_timeout_seconds=float(os.getenv("STT_WS_INIT_TIMEOUT_SECONDS", cls.ws_init_timeout_seconds)),
        )
        settings.validate()
        return settings

    def validate(self):
        validate_api_key(self.api_key)
        if self.max_ws_connections < 1 or self.max_file_requests < 1:
            raise ValueError("STT capacity limits must be positive")
        for name, value in (
            ("STT_FILE_TIMEOUT_SECONDS", self.file_timeout_seconds),
            ("STT_WS_INIT_TIMEOUT_SECONDS", self.ws_init_timeout_seconds),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0.0 < self.vad_threshold < 1.0:
            raise ValueError("VAD_THRESHOLD must be between 0 and 1")
        if self.vad_min_speech_ms < 0 or self.vad_min_silence_ms < 0:
            raise ValueError("VAD duration settings must be non-negative")
        if self.vad_max_speech_seconds <= 0:
            raise ValueError("VAD_MAX_SPEECH_SECONDS must be positive")
        if self.model_precision not in {"int8", "fp32", "int8-fp32"}:
            raise ValueError("MODEL_PRECISION must be int8, fp32, or int8-fp32")
