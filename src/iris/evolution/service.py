"""一次模型调用整理项目经验，资格与项目锁由宿主提供。"""

import asyncio
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..exceptions import IrisEvolutionError, IrisSkillError, IrisTemplateError
from ..message import LLMRequest, LLMResponse, Msg
from ..message.llm import ResponseFormat
from ..observability.facts import record_source_adoption
from ..observability.provider import observe_provider
from ..observability.service import Observability
from ..prompts import PromptSnapshot, PromptSource
from ..providers.protocols import CompletionProvider
from ..skill.frontmatter import split_frontmatter
from ..utils.background_io import BackgroundIO
from ..utils.files import atomic_write_text
from ..utils.generation_worker import check_generation_cancelled
from ..utils.sources import SourceDocument
from ..utils.structured_output import structured_output
from . import models, revision
from .config import EvolutionConfig
from .materials import EvolutionMaterialStore
from .models import EvolutionMaintenanceScope, EvolutionMaterial, EvolutionResult, RevisionItem

_FRONTMATTER = """---
name: project-experience
description: 本项目实际经历提炼的工作约定、适用条件与可复用方法。
---

"""
_EFFECT = "首次生成由新 runner 发现，已登记 Skill 在下次 load_skill 时读取新正文。"
_INSTRUCTIONS = """返回 body、reason 和可选 issue。
body 为完整 Markdown 正文，不含 frontmatter；null 表示 no-change。
reason 简要说明更新或保持原因。模型不能选择文件路径、改写其它目标或决定材料消费位置。
正文不得超过输入的 skill_max_chars；完整文件须能由现有 Skill loader 读取。
仅在本批材料揭示具体机制问题时提出 issue；普通事实缺失或单次失败不要求修订。
issue.targets 只能选输入中的开放目标；evidence 的 ref 必须来自本批材料，quote 必须逐字引用原文。
引用全部支持该问题的来源，必要片段随问题保留；没有具体问题或没有开放目标时 issue 为 null。
仅返回符合以下 JSON Schema 的 JSON，不附加文字或代码围栏。"""

class _IssueProposal(BaseModel):
    """必须由本批原文支持的待修订问题。"""
    model_config = ConfigDict(extra="forbid")
    description: str = Field(pattern=r"\S")
    targets: tuple[models.RevisionTarget, ...] = Field(min_length=1)
    evidence: tuple[models.RevisionEvidence, ...] = Field(min_length=1)

class _SkillResponse(BaseModel):
    """模型只决定正文或 no-change，程序拥有发布目标和固定 frontmatter。"""
    model_config = ConfigDict(extra="forbid")
    body: str | None = Field(pattern=r"\S")
    reason: str = Field(pattern=r"\S")
    issue: _IssueProposal | None = None

_SKILL_CONTRACT = _INSTRUCTIONS + "\n" + json.dumps(
    _SkillResponse.model_json_schema(), ensure_ascii=False)

def project_skill_prompt_description() -> tuple[str, dict[str, Any]]:
    """提供经验整理使用的变量说明与输出契约。"""
    return "无模板变量；当前 Skill、材料、目标与额度由 user 消息提供。\n" + _SKILL_CONTRACT, {}

def _check_cancelled() -> None:
    check_generation_cancelled()
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError

@dataclass(kw_only=True, eq=False)
class EvolutionService:
    """在宿主的项目锁内整理经验或修订策略。"""
    workspace_root: Path
    skill_path: Path
    store: EvolutionMaterialStore
    provider: CompletionProvider
    model: str
    config: EvolutionConfig
    prompt_source: PromptSource
    prompt_targets: tuple[revision.PromptTarget, ...] = ()
    config_target: revision.ConfigTarget | None = None
    observability: Observability | None = None

    def __post_init__(self) -> None:
        self.observability = self.observability or Observability()
        self.provider = observe_provider(self.provider, self.observability)
        self._allowed_targets = frozenset(
            [("prompt", name) for name in self.config.prompt_targets]
            + [("config", name) for name in self.config.config_targets])
        io = BackgroundIO()
        self.run_async_io = io.run
        self.wait_pending_io = io.wait_pending

    async def alist_pending_sources(self) -> tuple[models.EvolutionSource, ...]:
        """列出已捕获完整且未消费的来源，由宿主再判断生命周期资格。"""
        return await self.run_async_io(self.store.list_pending_sources)

    async def alist_pending_sessions(self) -> tuple[models.EvolutionSession, ...]:
        """提供宿主请求的会话归属，由 harness 判定 WAITING 与 reader 资格。"""
        return await self.run_async_io(self.store.list_pending_sessions)

    async def aread_learning_readiness(self) -> models.EvolutionLearningReadiness:
        """异步读取原文就绪短状态，不触发准入或生成。"""
        return await self.run_async_io(self.store.read_learning_readiness)

    async def ahas_pending_revisions(self, *, scope: EvolutionMaintenanceScope) -> bool:
        """按当前目标和宿主资格查询修订候选。"""
        return await self.run_async_io(lambda: self.store.has_pending_revisions(
            allowed_sources=scope.allowed_sources, allowed_sessions=scope.allowed_sessions,
            allowed_targets=self._allowed_targets))

    async def aadmit_learning_sources(
        self, *, allowed_sources: frozenset[tuple[str, str]], threshold: int
    ) -> models.EvolutionLearningReadiness:
        """提交宿主当前合格范围的准入。"""
        return await self.run_async_io(lambda: self.store.admit_learning_sources(
            allowed_sources=allowed_sources, threshold=threshold), complete_on_cancel=True)

    async def enqueue_revision(self, request: models.RevisionRequest) -> RevisionItem:
        """校验开放目标并登记宿主请求。"""
        revision.check_targets(request.targets, self.config)
        item = RevisionItem.model_construct(
            description=request.description, targets=request.targets,
            origin=models.HostOrigin.model_construct(session=request.session))
        await self.run_async_io(lambda: self.store.enqueue_revision(item), complete_on_cancel=True)
        return item

    def _prompt(self, prompt_id: str, contract: str) -> tuple[PromptSnapshot, str]:
        try:
            snapshot = self.prompt_source.snapshot()
            strategy = snapshot.render(prompt_id, {})
            path = self.config.policy_skill
            asset = "self-evolution/SKILL.md"
            policy = (self.workspace_root / path if path else
                      files("iris.evolution").joinpath(asset)).read_text(encoding="utf-8")
            policy_body = split_frontmatter(policy)[1]
        except (OSError, UnicodeError, IrisTemplateError, IrisSkillError) as exc:
            raise IrisEvolutionError("项目修订策略读取失败", error=str(exc)) from exc
        source = str(self.workspace_root / path) if path else f"iris.evolution/{asset}"
        document = SourceDocument("evolution_policy", source, policy)
        record_source_adoption(owner_kind="evolution", source_kind="prompt_snapshot",
            boundary=prompt_id, documents=(*snapshot.source_documents(), document))
        return snapshot, f"{strategy}\n\n策略 Skill：\n{policy_body}\n\n固定输出契约：\n{contract}"

    def _read_skill(self) -> str | None:
        try:
            return self.skill_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def _request(self, prompt: str, content: str, fmt: ResponseFormat) -> LLMRequest:
        return LLMRequest(model=self.model, messages=[Msg.system(prompt), Msg.user(content)],
                          max_tokens=self.config.output_budget_tokens, temperature=0,
                          response_format=fmt)

    def _prepare(self, materials: tuple[EvolutionMaterial, ...]
                 ) -> tuple[str | None, tuple[EvolutionMaterial, ...], LLMRequest]:
        _, prompt = self._prompt("project_skill_update", _SKILL_CONTRACT)
        try:
            baseline = self._read_skill()
            current_body = split_frontmatter(baseline)[1] if baseline is not None else ""
        except (OSError, UnicodeError, IrisSkillError) as exc:
            raise IrisEvolutionError("项目经验策略或当前 Skill 读取失败", error=str(exc)) from exc
        cfg = self.config
        prefix = json.dumps({"current_skill": current_body, "skill_max_chars": cfg.skill_max_chars},
                            ensure_ascii=False)[:-1] + ', "materials": ['
        targets = {"prompt": cfg.prompt_targets, "config": cfg.config_targets}
        suffix = '], "open_targets": ' + json.dumps(targets, ensure_ascii=False) + "}"
        serialized: list[str] = []
        response_format = structured_output(_SkillResponse)
        request = None
        for material in materials:
            check_generation_cancelled()
            serialized.append(json.dumps(material.model_dump(mode="json"), ensure_ascii=False))
            content = prefix + ", ".join(serialized) + suffix
            candidate = self._request(prompt, content, response_format)
            if self.provider.estimate_input_tokens(candidate) > cfg.input_budget_tokens:
                serialized.pop()
                break
            request = candidate
        if request is None:
            raise IrisEvolutionError("项目经验输入预算不足以容纳完整消息与策略")
        return baseline, materials[:len(serialized)], request

    def _parse(self, response: LLMResponse) -> tuple[_SkillResponse, str | None]:
        if response.finish_reason != "stop":
            raise IrisEvolutionError("项目经验响应未完整结束", finish_reason=response.finish_reason)
        try:
            parsed = _SkillResponse.model_validate_json(response.to_msg().text)
        except ValidationError as exc:
            raise IrisEvolutionError("项目经验输出不符合正文与原因契约") from exc
        if parsed.body is None:
            return parsed, None
        body = parsed.body.strip()
        content = f"{_FRONTMATTER}{body}\n"
        if (len(body) > self.config.skill_max_chars or len(content) > 50000
                or len(content.splitlines()) > 1000):
            raise IrisEvolutionError("项目经验输出超过 Skill 正文或完整加载额度")
        return parsed, content

    def _bind_issue(self, proposal: _IssueProposal | None,
                    selected: tuple[EvolutionMaterial, ...]) -> RevisionItem | None:
        if proposal is None:
            return None
        revision.check_targets(proposal.targets, self.config)
        records = {r.ref: (m.source, r.text) for m in selected for r in m.records}
        sources: list[models.EvolutionSource] = []
        for evidence in proposal.evidence:
            current = records.get(evidence.ref)
            if current is None or evidence.quote not in current[1]:
                raise IrisEvolutionError("修订问题原文引用不匹配", ref=evidence.ref)
            sources.append(current[0])
        return RevisionItem.model_construct(
            description=proposal.description, targets=proposal.targets, evidence=proposal.evidence,
            origin=models.ExperienceOrigin.model_construct(sources=tuple(dict.fromkeys(sources))))

    def _commit(self, baseline: str | None, content: str | None, result: EvolutionResult,
                batch: tuple[EvolutionMaterial, ...], issue: RevisionItem | None
                ) -> EvolutionResult:
        check_generation_cancelled()
        try:
            if self._read_skill() != baseline:
                return EvolutionResult(status="conflict", reason="生成期间项目经验已修改",
                                       usage=result.usage)
            if content is not None:
                atomic_write_text(self.skill_path, content)
        except (OSError, UnicodeError) as exc:
            raise IrisEvolutionError("项目经验文件发布失败", path=str(self.skill_path)) from exc
        self.store.consume(batch, result, issue=issue)
        return result

    def _prepare_review(self, item: RevisionItem) -> tuple[revision.RevisionContext, LLMRequest]:
        snapshot, prompt = self._prompt("evolution_review", revision.REVIEW_CONTRACT)
        context = revision.prepare_revision(
            prompt_snapshot=snapshot, targets=item.targets,
            prompt_targets=self.prompt_targets, config_target=self.config_target)
        payload = {"issue": item.model_dump(mode="json"), "targets": context.model_input}
        request = self._request(prompt, json.dumps(payload, ensure_ascii=False), "json_object")
        if self.provider.estimate_input_tokens(request) > self.config.input_budget_tokens:
            raise IrisEvolutionError("策略修订完整输入超过预算")
        return context, request

    def _commit_revision(self, item: RevisionItem, candidate: revision.PreparedRevision,
                         usage: dict[str, int]) -> EvolutionResult:
        published = revision.publish_revision(candidate)
        result = EvolutionResult(
            stage="revision", revision_id=item.id, targets=candidate.targets, usage=usage,
            status=("no_change" if candidate.action == "no_change" else "updated")
            if published else "conflict",
            reason=candidate.reason if published else "目标文件在生成期间已被修改",
            effect=candidate.effect if published else "原文件与待处理问题保持原样。",
        )
        if published:
            self.store.settle_revision(item.id, result)
        return result

    async def _complete(self, request: LLMRequest, purpose: str,
                        usage: dict[str, int]) -> LLMResponse:
        _check_cancelled()
        with self.observability.bind({"iris.model.purpose": purpose}):
            response = await self.provider.complete(request)
        usage.update(input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                     total_tokens=response.total_tokens)
        _check_cancelled()
        return response

    async def _revise(self, item: RevisionItem, scope: EvolutionMaintenanceScope,
                      usage: dict[str, int]) -> EvolutionResult:
        async def check() -> None:
            origin = item.origin
            allowed = (await scope.check(origin.sources) if origin.kind == "experience"
                       else await scope.check_session(origin.session))
            if not allowed:
                raise asyncio.CancelledError
            _check_cancelled()

        context, request = await self.run_async_io(lambda: self._prepare_review(item))
        await check()
        response = await self._complete(request, "evolution_revision", usage)
        candidate = await self.run_async_io(lambda: revision.prepare_candidate(response, context))
        await check()
        return await self.run_async_io(lambda: self._commit_revision(item, candidate, usage),
                                       complete_on_cancel=True)

    async def _experience(self, scope: EvolutionMaintenanceScope,
                          usage: dict[str, int]) -> EvolutionResult:
        ready = await self.aread_learning_readiness()
        empty = scope.experience_sources.intersection(
            (item.source.lifecycle_source_id, item.source.run_id)
            for item in ready.sources if item.complete and not item.has_content)
        pending = await self.run_async_io(
            lambda: self.store.read_pending(allowed_sources=empty or scope.experience_sources))
        selected = pending.items
        if not selected:
            return EvolutionResult(status="empty")
        baseline = content = issue = None
        reason = "本批仅含过滤后的空区间"
        if not empty:
            baseline, selected, request = await self.run_async_io(
                lambda: self._prepare(pending.items))
        sources = tuple(dict.fromkeys(item.source for item in selected))
        if not empty and any(r.text.strip() for item in selected for r in item.records):
            if not await scope.check(sources):
                raise asyncio.CancelledError
            response = await self._complete(request, "evolution_experience", usage)
            parsed, content = await self.run_async_io(lambda: self._parse(response))
            reason, issue = parsed.reason, self._bind_issue(parsed.issue, selected)
        if not await scope.check(sources):
            raise asyncio.CancelledError
        _check_cancelled()
        ranges = tuple(models.EvolutionRange.model_construct(
            source=m.source, start_message_count=m.start_message_count,
            end_message_count=m.end_message_count) for m in selected)
        step = EvolutionResult(status="updated" if content else "no_change", reason=reason,
                               usage=usage, consumed_ranges=ranges, has_more=issue is not None,
                               effect=_EFFECT if content else "项目 Skill 保持原样。")
        if empty:
            await self.run_async_io(lambda: self.store.consume(selected, step),
                                    complete_on_cancel=True)
            return step
        return await self.run_async_io(
            lambda: self._commit(baseline, content, step, selected, issue), complete_on_cancel=True)

    async def maintain_cycle(self, *, scope: EvolutionMaintenanceScope) -> EvolutionResult:
        """项目锁内优先处理合格修订，每次只执行一项维护。"""
        item = None
        usage: dict[str, int] = {}
        if not scope.experience_only:
            revisions = await self.run_async_io(lambda: self.store.read_pending_revisions(
                allowed_sources=scope.allowed_sources, allowed_sessions=scope.allowed_sessions,
                allowed_targets=self._allowed_targets,
                requested_revision_id=scope.requested_revision_id))
            item = revisions[0] if revisions else None
        try:
            result = (await self._revise(item, scope, usage) if item
                      else await self._experience(scope, usage))
        except (Exception, asyncio.CancelledError) as exc:
            result = EvolutionResult(
                stage="revision" if item else "experience", revision_id=item.id if item else None,
                targets=item.targets if item else (), reason=str(exc) or type(exc).__name__,
                status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                usage=usage)
            await self.run_async_io(lambda: self.store.record_step(result), complete_on_cancel=True)
            self._report(result)
            if item is None:
                raise
            return result
        if result.status == "conflict":
            await self.run_async_io(lambda: self.store.record_step(result), complete_on_cancel=True)
        self._report(result)
        if result.status in {"updated", "no_change"}:
            try:
                _check_cancelled()
                more = result.has_more or await self.ahas_pending_revisions(scope=scope) or (
                    await self.run_async_io(lambda: self.store.has_pending_materials(
                        allowed_sources=scope.experience_sources)))
                return result.model_copy(update={"has_more": more})
            except asyncio.CancelledError:
                if item is None:
                    raise
        return result

    def _report(self, result: EvolutionResult) -> None:
        self.observability.maintenance_result(
            "evolution", result.stage, result.status, revision_id=result.revision_id)
