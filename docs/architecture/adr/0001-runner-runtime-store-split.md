# ADR-0001: Separate AgentRunner (Harness), AgentRuntime (Engine), and LifecycleStore

- **Status**: Accepted
- **Date**: 2026-10-08
- **Scope**: `iris.harness`, `iris.runtime`, `iris.lifecycle`, `iris.store`

## Context

An Agent task is more than a single model-tool loop: a host application must create logical runs, suspend for human approval/questions, survive process restarts, cancel in-flight work cleanly, and share one durable state across CLI, Python scripts, and Web/SSE gateways. Putting loop stepping, persistence selection, cancellation waiting, and recovery inside one monolithic class couples every host adapter to loop internals and makes state transitions impossible to test independently.

## Decision

Split execution into three strict ownership layers:

1. **`iris.harness.AgentRunner` (complete-run owner)**: Owns logical Run creation, `resume()`, `recover()`, durable cancellation, observer delivery, and store/resource lifecycle. Optional `SessionManager` sits above `AgentRunner` as a process-local single-session admission coordinator.
2. **`iris.runtime.AgentRuntime` (activation inner engine)**: Drives a single activation (context assembly, budgeting/compaction, provider calls, tool bridge). It never selects a database or exposes public recovery; it commits exact facts solely through `RuntimeCommitPort`.
3. **`iris.lifecycle` + `iris.store` (authoritative state contract & storage)**: `iris.lifecycle` defines immutable snapshots, CAS commands, and the synchronous `LifecycleStore` protocol; `iris.store` provides `InMemoryLifecycleStore` and `SQLiteStore`.

## Alternatives Considered

- **Single monolithic `Agent` class with built-in SQLite**: Simpler for a toy script, but breaks custom storage, complicates HITL resume across processes, and forces tests to mock persistence inside the loop.
- **Store-driven orchestration (DB workers polling runs)**: Adds deployment and background daemon complexity incompatible with a lightweight, embeddable Python library.

## Consequences

- **Positive**: Hosts integrate against one stable `AgentRunner` facade; runtime stepping and store CAS contracts are tested independently; `InMemoryLifecycleStore` and `SQLiteStore` share one contract test suite.
- **Trade-off**: Contributors must distinguish `Session`, `Run`, `Activation`, and `Checkpoint` rather than treating a conversation as a flat message list.
