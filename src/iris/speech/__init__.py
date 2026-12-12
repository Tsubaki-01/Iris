"""服务商无关的流式语音转录接口。"""
from .config import SpeechConfig
from .factory import SpeechAdapter, SpeechClient, create_speech_client
from .models import TranscriptionEvent

__all__ = [
    "SpeechAdapter", "SpeechClient", "SpeechConfig", "TranscriptionEvent", "create_speech_client",
]
