"""经验选材的无损去重。"""

import json
from pathlib import Path
from typing import Any

import pytest

from iris.evolution.models import EvolutionMaterial
from iris.exceptions import IrisEvolutionError
from iris.message import LLMRequest

from .test_project_skill import append_source, prepare


@pytest.mark.parametrize("capacity", [0, 1, 2, 3])
def test_prepare_serializes_each_material_once_and_preserves_prefix_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capacity: int
) -> None:
    """用实际请求文本长度锁定边界，同时统计真实材料序列化。"""
    service, provider, _ = prepare(tmp_path)
    append_source(service, "second")
    append_source(service, "third")
    materials = service.store.read_pending(
        allowed_sources=frozenset({("host", "run"), ("host", "second"), ("host", "third")})
    ).items
    payloads = [
        json.dumps(
            {
                "current_skill": "",
                "skill_max_chars": service.config.skill_max_chars,
                "materials": [item.model_dump(mode="json") for item in materials[:count]],
                "open_targets": {
                    "prompt": service.config.prompt_targets,
                    "config": service.config.config_targets,
                },
            },
            ensure_ascii=False,
        )
        for count in range(1, 4)
    ]
    budget = len(payloads[capacity - 1]) if capacity else len(payloads[0]) - 1
    service.config = service.config.model_copy(update={"input_budget_tokens": budget})
    estimated: list[str] = []

    def estimate(request: LLMRequest) -> int:
        estimated.append(request.messages[1].text)
        return len(request.messages[1].text)

    provider.estimate_input_tokens = estimate
    serialized: list[str] = []
    dump = EvolutionMaterial.model_dump

    def tracked_dump(material: EvolutionMaterial, **kwargs: Any) -> dict[str, Any]:
        serialized.append(material.source.run_id)
        return dump(material, **kwargs)

    monkeypatch.setattr(EvolutionMaterial, "model_dump", tracked_dump)
    if capacity == 0:
        with pytest.raises(IrisEvolutionError, match="预算"):
            service._prepare(materials)
    else:
        baseline, selected, request = service._prepare(materials)
        assert baseline is None
        assert selected == materials[:capacity]
        assert request.messages[1].text == payloads[capacity - 1]
    attempted = min(capacity + 1, len(materials))
    assert estimated == payloads[:attempted]
    assert serialized == [item.source.run_id for item in materials[:attempted]]
    assert provider.requests == []
