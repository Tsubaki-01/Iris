"""记忆系统配置和服务装配。"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from pydantic import Field, StringConstraints

from ..exceptions import IrisConfigError
from ..prompts import PromptSource
from ..providers.protocols import CompletionProvider
from .generation_models import MemoryGenerationConfig
from .mirror import FileMemoryMirror
from .models import MemoryOverviewConfig, _Strict
from .service import MemoryService
from .sqlite import SQLiteMemoryStore

if TYPE_CHECKING:
    from ..observability.service import Observability

class MemoryConfig(_Strict):
    """记忆系统声明式配置。"""
    enabled: bool = False
    root: str = ".iris/memory"
    path: str = ".iris/memory/memory.db"
    read_namespaces: list[Annotated[str, StringConstraints(pattern=r"\S")]] = Field(
        default_factory=lambda: ["project"]
    )
    write_namespace: str = Field(default="project", pattern=r"\S")
    overview: MemoryOverviewConfig = Field(default_factory=MemoryOverviewConfig)
    generation: MemoryGenerationConfig = Field(default_factory=MemoryGenerationConfig)

def build_memory_service_from_config(
    config: MemoryConfig, workspace_root: Path, *, memory_service: MemoryService | None = None,
    overview_provider: CompletionProvider | None = None, overview_model: str | None = None,
    prompt_source: PromptSource | None = None, observability: Observability | None = None,
) -> MemoryService | None:
    """按 memory 开关选择宿主服务或构造 SQLite 服务。"""
    if not config.enabled:
        return None
    if memory_service is not None:
        return memory_service
    root = resolve_memory_path(config.root, workspace_root)
    path = resolve_memory_path(config.path, workspace_root)
    store = SQLiteMemoryStore(path)
    mirror = FileMemoryMirror(root, workspace_root=workspace_root)
    mirror.initialize_layout()
    return MemoryService(
        store, mirror=mirror, overview_provider=overview_provider, overview_model=overview_model,
        overview_config=config.overview, generation_provider=overview_provider,
        generation_model=overview_model, generation_config=config.generation,
        prompt_source=prompt_source, observability=observability,
    )

def resolve_memory_path(value: str, workspace_root: Path) -> Path:
    """将 memory 配置路径解析到 workspace 内。"""
    if not value.strip():
        raise IrisConfigError("memory 路径不能为空")
    root = workspace_root.resolve(strict=False)
    resolved = (root / value).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise IrisConfigError(
            "memory 路径不在 workspace 内", path=value, workspace_root=str(root),
        ) from exc
    return resolved
