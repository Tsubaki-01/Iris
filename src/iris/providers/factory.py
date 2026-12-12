"""Provider client 工厂。"""
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..config import ProviderConfig, get_config, is_config_initialized
from ..exceptions import IrisConfigError, IrisProviderError, IrisValidationError
from .client import ProviderClient

BUILTIN_PROVIDER_IDS = frozenset({"openai", "anthropic", "deepseek"})
class ModelRoute(BaseModel):
    """模型路由解析结果。"""
    model_config = ConfigDict(frozen=True)
    provider: str
    model: str

def parse_model_route(model: str) -> ModelRoute:
    """解析 `provider/model` 格式的模型字符串。"""
    provider, separator, provider_model = model.partition("/")
    if not separator or not provider or not provider_model:
        raise IrisValidationError("模型字符串必须使用 provider/model 格式", model=model)
    return ModelRoute(provider=provider, model=provider_model)

def create_provider_client(
    model: str | ModelRoute, *, api_style: Literal["responses", "chat_completions"] = "responses",
    api_key: str | None = None, base_url: str | None = None, timeout: float | None = None,
    headers: dict[str, str] | None = None,
) -> ProviderClient:
    """根据模型路由创建 provider client。"""
    route = model if isinstance(model, ModelRoute) else parse_model_route(model)
    provider = route.provider
    config = get_config() if is_config_initialized() else None
    custom = config.providers.get(provider) if config else None
    if provider in BUILTIN_PROVIDER_IDS:
        if provider == "deepseek":
            settings = ProviderConfig(
                litellm_provider="openai" if api_style == "responses" else "deepseek",
                base_url="https://api.deepseek.com",
            )
        else:
            settings = ProviderConfig(litellm_provider=provider)
        if custom:
            settings = settings.model_copy(update=custom.model_dump(exclude_unset=True))
    elif custom and custom.base_url:
        settings = custom
    else:
        raise IrisProviderError("未注册 provider", provider=provider)
    if not api_key and config:
        api_key = config.provider_api_keys.get(provider) or config.api_key
    if not api_key:
        raise IrisConfigError("缺少 provider API key", provider=provider)
    return ProviderClient(
        provider=provider, api_style=api_style, litellm_provider=settings.litellm_provider,
        api_key=api_key, base_url=base_url or settings.base_url, timeout=timeout,
        headers={**settings.headers, **(headers or {})},
    )
__all__ = ["BUILTIN_PROVIDER_IDS", "ModelRoute", "create_provider_client", "parse_model_route"]
