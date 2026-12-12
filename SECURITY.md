# Security Policy

## Supported Versions

Iris is currently in active pre-1.0 development. Security fixes are applied to the default branch (`master`) and included in the next release.

## Reporting a Vulnerability

Please **do not** open public GitHub issues for suspected security vulnerabilities.

Instead, report vulnerabilities privately through [GitHub Security Advisories](https://github.com/Tsubaki-01/Iris/security/advisories/new) on this repository with:

- A clear description of the vulnerability and affected module(s)
- Minimal reproduction steps or proof-of-concept configuration
- Impact assessment (e.g., workspace escape, permission bypass, credential leakage)

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Security Model & Boundaries

Iris is a **local-first Agent Kit** embedded into a host application:

- **Workspace containment**: Built-in file tools enforce `permissions.workspace` path containment via `WorkspacePolicy`. Symlinks escaping the workspace are rejected.
- **Permission gates**: Write (`writes`) and command execution (`execute`) default to `confirm` (requiring explicit human approval through typed HITL).
- **Command execution**: Native command execution runs on the host under the current user's OS privileges; optional Docker execution (`command.backend: docker`) isolates commands inside a configured local container without silently falling back to Native.
- **Custom Python tools & MCP**: User-registered Python functions, hooks, middlewares, and external MCP servers execute with host process privileges—only register trusted code and servers.
- **Credentials**: Provider API keys belong in process environment variables or an explicit `--env-file`, never inside `agent.yaml` or committed repositories.
