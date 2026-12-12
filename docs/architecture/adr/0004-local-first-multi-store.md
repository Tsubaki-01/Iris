# ADR-0004: Local-First Purpose-Fit Storage Over a Unified Database

- **Status**: Accepted
- **Date**: 2026-10-08
- **Scope**: `iris.store`, `iris.memory`, `iris.evolution`, `iris.todo`, `iris.context`, `iris.tools`

## Context

Iris manages several distinct kinds of local state: transactional run lifecycles, searchable long-term memory, evolution material and revision queues, human-editable session task checklists, structured working memory, tool artifacts, and imported images. Forcing every artifact into a single database schema makes human-edited files awkward and couples optional modules tightly to the core lifecycle store.

## Decision

Keep each state domain in the local format that matches its access and editing pattern:

- **Lifecycle & Goal (`session.db`)**: Transactional SQLite (or in-memory) store with strict CAS revisions and checkpoint cursors.
- **Long-term Memory (`memory.db` + Markdown mirror)**: Dedicated SQLite + FTS index as source of truth, projected to human-readable Markdown files (`.iris/memory/namespaces/...`).
- **Project Evolution (`evolution.db` + `SKILL.md`)**: Dedicated SQLite store for captured materials, pending revision requests, and step progress; publishes experience as standard `SKILL.md`.
- **Session Todo & Working Memory**: Plain workspace files (`.iris/todos/<hex>.md` and `.iris/working-memory/<hex>.json`) editable by ordinary file tools or humans without custom DB tooling.
- **Tool Artifacts & Images**: Local files under workspace `.iris/` referenced by path/metadata rather than stored as huge DB blobs.

When a coordinated point-in-time snapshot across all domains is needed, `environment_recovery` freezes and publishes them atomically together.

## Alternatives Considered

- **Single monolithic SQLite DB for everything**: Forces Todo checklists and binary images through DB APIs, breaks direct file editing, and couples optional features into core lifecycle migrations.
- **Pure flat-file JSON logs for Run lifecycle**: Cannot provide atomic CAS transitions, activation fences, or crash-safe tool-claim locking.

## Consequences

- **Positive**: Zero external database server required; simple features stay human-inspectable files; optional domains (`memory`, `evolution`, `todo`) have zero schema impact when disabled.
- **Trade-off**: Hosts performing manual backup/migration must back up the workspace files alongside SQLite databases (or use `save_environment_snapshot()`).
