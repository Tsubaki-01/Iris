"""按配置构建语音客户端，校验 PCM 输入并委托转录。"""
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import aclosing
from typing import Protocol, cast

from ..config import get_config
from ..exceptions import IrisConfigError, IrisSpeechError
from .adapters.dashscope_funasr import DashScopeFunASRAdapter
from .adapters.doubao import DoubaoASRAdapter
from .config import SpeechAdapterName, SpeechConfig
from .models import TranscriptionEvent


class SpeechAdapter(Protocol):
    """将已检查的 PCM 流映射为完整文本快照。"""
    def stream(self, audio: AsyncIterable[bytes]) -> AsyncGenerator[TranscriptionEvent, None]:
        """返回拥有本次连接与任务的可关闭异步生成器。"""

def _check_pcm_chunk(chunk: bytes) -> None:
    if not chunk:
        raise IrisSpeechError("PCM 音频块不能为空")
    if len(chunk) % 2:
        raise IrisSpeechError("PCM 音频块必须按 16-bit 采样点对齐")

async def _checked_audio(first: bytes,
                         remaining: AsyncIterator[bytes]) -> AsyncGenerator[bytes, None]:
    yield first
    async for chunk in remaining:
        _check_pcm_chunk(chunk)
        yield chunk

class SpeechClient:
    """复用 adapter 的公共转录入口，每次调用独立管理流的关闭。"""
    def __init__(self, adapter: SpeechAdapter) -> None:
        self._adapter = adapter

    async def stream(self, audio: AsyncIterable[bytes]) -> AsyncGenerator[TranscriptionEvent, None]:
        """惰性消费 raw PCM，并直接转发 adapter 的完整文本事件。"""
        remaining = aiter(audio)
        try:
            first = await anext(remaining)
        except StopAsyncIteration:
            raise IrisSpeechError("PCM 音频流不能为空") from None
        _check_pcm_chunk(first)
        async with (aclosing(_checked_audio(first, remaining)) as checked,
                    aclosing(self._adapter.stream(checked)) as events):
            async for event in events:
                yield event

def create_speech_client(config: SpeechConfig, *,
                         api_key: str | None = None) -> SpeechClient | None:
    """按已验证配置选择 adapter，构造过程不连接服务或读取音频。"""
    if not config.enabled:
        return None
    adapter_name = cast(SpeechAdapterName, config.adapter)
    if api_key is not None:
        api_key = api_key.strip()
        if not api_key:
            raise IrisConfigError("显式语音 API key 不能为空", adapter=adapter_name)
    else:
        api_key = get_config().provider_api_keys.get(adapter_name)
        if api_key is None:
            raise IrisConfigError("缺少语音服务专属 API key", adapter=adapter_name)
    adapter_type = DoubaoASRAdapter if adapter_name == "doubao_asr" else DashScopeFunASRAdapter
    adapter = adapter_type(endpoint=cast(str, config.endpoint), model=cast(str, config.model),
                           api_key=api_key)
    return SpeechClient(adapter)
