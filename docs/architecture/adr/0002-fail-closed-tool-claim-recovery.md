# ADR-0002: Fail-Closed Tool Claim Recovery (`outcome_unknown`)

- **Status**: Accepted
- **Date**: 2026-10-08
- **Scope**: `iris.runtime`, `iris.harness`, `iris.lifecycle`, `iris.store`

## Context

When a process crashes or loses control after an Agent starts executing a tool (e.g., writing a file, running a shell command, calling an external MCP server), durable chat history alone cannot prove whether the external side effect succeeded, partially succeeded, or never happened. Blindly replaying the tool call on recovery risks duplicate writes or destructive side effects; pretending it failed misleads the model and host.

## Decision

Model every tool call with an explicit durable lifecycle:

1. **`prepared`**: Recorded atomically with the committed model step.
2. **`claimed`**: Recorded durably *before* invoking the tool body.
3. **`committed`**: Recorded with the confirmed `ToolResult` once execution returns.
4. **`outcome_unknown`**: If recovery (`recover()`) encounters an unsettled `claimed` tool call—or if execution cannot confirm its outcome—settle the Run fail-closed with `RunStopReason.OUTCOME_UNKNOWN` and `ToolError` attribution instead of automatically replaying the tool.

## Alternatives Considered

- **Automatic retry on recovery**: Unsafe for non-idempotent writes, shell commands, and external API calls.
- **No pre-execution claim**: Makes crash recovery indistinguishable from "tool never started", silently repeating already-executed side effects.

## Consequences

- **Positive**: Prevents accidental duplicate side effects during crash recovery and makes uncertain external outcomes explicit to the host application.
- **Trade-off**: Hosts must handle `RunStopReason.OUTCOME_UNKNOWN` as a distinct terminal outcome rather than assuming every interrupted Run can be resumed blindly.
