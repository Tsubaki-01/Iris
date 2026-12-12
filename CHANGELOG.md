# Changelog

All notable changes to Iris are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Environment Recovery**: Optional root-level `environment_recovery` for atomic saving and offline restoration of workspace files, Docker container image snapshots, lifecycle SQLite, and bound Memory/Evolution stores.
- **Context Engineering**:
  - Persistent `SessionContextWindow.result_projections` for stable tool-result pruning across steps and recovery.
  - Session JSON working memory (`context_policy.working_memory`) with `update_working_memory` tool and per-step injection.
  - Structured `ContextPreparation` telemetry and `ConfigurationApplied` / `SourceAdopted` adoption facts.
- **Memory & Evolution**:
  - Dual-threshold learning admission (`maintenance.idle_seconds` + `maintenance.min_pending_runs`).
  - Structured-output schemas for Memory generation and Evolution project-skill generation, plus flush output-truncation halving retry.
  - Unified Evolution SQLite archive with bounded full-detail retention (latest 10 settled attempts).
- **Tools & Evals**:
  - Built-in DeepSeek web search and fetch (`tools.web_provider: deepseek`).
  - Trajectory export (`collect_trajectory` / `write_trajectory`) and repository-level Inspect AI & Harbor evaluation adapters under `evals/`.
- **Open-Source Documentation Structure**:
  - Added bilingual `README.md` / `README_zh.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, and `.github/` issue & PR templates.
  - Reorganized `docs/` into Diataxis quadrants (`getting-started/`, `guides/`, `architecture/` + `adr/`, `reference/`) and added `docs/guides/troubleshooting.md`.

### Changed
- **Codebase Simplification**: Deduplicated lifecycle store state transitions (`SQLiteStore` / `InMemoryLifecycleStore`), unified `AgentRunner` activation assembly, consolidated provider streaming drivers and `ToolExecutor` error/permission builders, replaced manual path containment helpers with `Path.is_relative_to()`, simplified Pydantic validators, and removed redundant internal wrappers and dead code across `src/iris/`.
- **Documentation Consolidation**: Consolidated 45 fragmented `docs/` pages and redundant per-package `src/iris/*/README*.md` duplicates into a single-source-of-truth `docs/` hierarchy synced with `docs/navigation.json`.

### Removed
- Removed unused legacy APIs: `ToolExecutionMode`, `DeferredToolIndex.naive_search`, `WorkspaceFileService.record_read`, `DefaultPermissionPolicy.workspace_policy`, and `ReadFileRecord.digest`.

## [0.1.0] - 2026-10-08

### Added
- Initial public release of Iris: YAML-first `AgentConfig`, `AgentRunner` / `AgentRuntime` / `LifecycleStore` (in-memory & SQLite), `SessionManager`, `SessionHistory`, typed HITL, Responses & Chat Completions providers, built-in file/web/command/Docker tools, MCP, Skills, Subagents, Hooks, ToolMiddleware, Memory, Evolution, Goal, Todo, Multimodal images, Speech ASR, Streaming Broker/Gateway (SSE & WebSocket), OpenTelemetry observability, and `iris chat` CLI.
