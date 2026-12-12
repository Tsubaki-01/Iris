# ADR-0003: Boundary-Only Validation and Single-Contract Evolution

- **Status**: Accepted
- **Date**: 2026-10-08
- **Scope**: Repository-wide (`src/iris/`)

## Context

As Iris grew across 25+ packages, defensive re-validation (`isinstance()`, `hasattr()`, `model_dump() -> model_validate()`, duplicate facade-vs-store parameter checks) and backward-compatibility shims accumulated across internal call chains. This duplicated invariants across multiple owners, inflated code size, obscured real security boundaries, and added maintenance drag.

## Decision

Enforce a five-layer validation ownership model:

1. **Raw / external boundary**: Validate once completely (YAML config, public SDK raw input, LLM tool arguments, provider/MCP/ASR responses, user files, SQLite/checkpoint load).
2. **Trusted typed world**: Internal components (`runtime`, `harness`, `lifecycle`, `tools`) pass typed objects directly without redundant re-validation or capability probing.
3. **State transitions**: Validate only the affected delta (phase, revision/CAS, activation fence, invariants) instead of rebuilding unchanged aggregates.
4. **Durable serialization**: Centralize JSON-safe/encoding validation at the commit/store serialization boundary.
5. **Security & operational guards stay mandatory**: Permission checks, workspace containment, activation fences, CAS/revision checks, recovery consistency, and pre-execution permission refresh are never weakened.

For pre-1.0 contract changes, adopt the new contract directly across all implementations, callers, test doubles, and docs rather than maintaining legacy shims or runtime signature probing.

## Alternatives Considered

- **Defensive checks at every function boundary**: Increases boilerplate and hides which layer actually owns an invariant.
- **Permanent compatibility adapters for internal protocols**: Causes combinatorial test and maintenance overhead during pre-1.0 iteration.

## Consequences

- **Positive**: Smaller, faster, easier-to-audit internal code with one explicit owner per invariant.
- **Trade-off**: Custom extensions (e.g., custom `LifecycleStore` or `CompletionProvider`) must match the current typed protocol signatures directly rather than relying on fallback probing.
