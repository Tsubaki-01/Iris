[中文](README.md)

# `iris.runtime`

`RuntimeFactory.from_config()` / `from_config_path()` accept `observability=`. A supplied service
overrides Agent YAML. Without one, enabled collection reads `get_config().observability` in the
shared assembly and creates an owned service. Disabled collection adds no global initialization
requirement and preserves provider identity. The main model and newly built Memory each wrap the
raw provider once; the environment and executor share the same observability service.
`owned_observability` is closed after MCP, command, and decision resources, including when those
closures fail. Synchronous assembly failure releases the service before ownership is transferred.
Direct factory users call `await runtime.environment.aclose()`; injected services remain host-owned.
Each cursor iteration binds its current `cursor.step_index` across preparation, main model calls,
and tools; recovery uses the restored index and leaving the scope restores host associations.
No step span is created. `iris.context.prepare` covers dynamic context/Todo collection, request
selection, and compaction, and ends before the main model call. Actual summary requests carry
`compaction` purpose; main complete/stream calls carry `main`. Existing business owners retain retries.
Preflight results, projected human answers/rejections, and HITL suspension that bypass the executor
emit only `iris.tool.decision`, with existing call identity, actual error code, and an interaction ID
when available. Executor owns tool intervals; harness owns activations and recovery control.
Runtime adds no state store or observability scheduler.

Source capture uses `RuntimeCapturePort.request_capture(run_id, through_count)`, injected through
`RuntimeEnvironment.capture_port`. Runtime does not choose Memory or project experience consumers.
Capture progress, terminal eligibility, learning schedules and locks stay with their respective owners.

`compaction_prompt_descriptions()` provides representative template variables and the natural-language
summary contract. Representative and actual compaction inputs share one variable projection; prompt
revision does not change the summary protocol.

Both RuntimeFactory entry points accept optional `prompt_source=`. Without an injected source,
shared assembly resolves the workspace and fills missing templates under `prompts.root` (default
`.iris/prompts`) before constructing Memory, Skill, or other consumers. All named templates use this
project source. Injected sources are used directly, and children borrow their root source.
Existing text is preserved; missing runtime templates never fall back to bundled seeds.
`RuntimeEnvironment.prompt_source` holds the source and `prompt_snapshot` the construction snapshot.
Goal, Todo, Memory context, Skill usage, and Decision instructions adopt edits with a new runtime;
their domain data keeps its existing refresh schedule. Custom system/context templates and all
loadable dependencies are frozen at assembly, while slot values remain dynamic. Standalone
`ContextBuilder` and `TemplateRenderer.render_file()` SDK usage still observes file updates.

Both RuntimeFactory entry points and Runner accept `decision_client=` through shared assembly.
The separate Decision configuration prepares one evaluator when either `tools.discovery` or
`memory.recall` is enabled; all-disabled requires no key. Only the corresponding ToolSearchTool or
MemorySearchTool receives it; the shared MemoryService remains independent. Hook factories run before resource creation;
the owned Jev client creates HTTP resources on its first evaluate. `RuntimeEnvironment.decision_client`
is borrowed by consumers; `owned_decision_client` is set only for assembly-owned instances and closed
after MCP/command cleanup, even when earlier cleanup fails. Children construct and close independent
clients; SDK-injected evaluators are never closed. See [Decision](../decision/README.md).

`RuntimeEnvironment.hook_dispatcher` holds the current Agent's optional process-local dispatcher;
it is never checkpointed. Environment construction connects the same dispatcher and command binding
to its tool executor. Both `RuntimeFactory.from_config()` and `from_config_path()` accept
`hooks: Sequence[HookRegistration] = ()` and `tool_middlewares: Sequence[ToolMiddleware] = ()`.
They share one internal assembly path with Runner. YAML `hooks` / `middleware.tools` come first,
followed by SDK items. Each factory runs once per assembly; that Agent reuses its instances across
sessions and Runs. Children assemble their own configuration without inheriting parent SDK items.

Factories synchronously return an async handler or `ToolMiddleware` through `factory(**options)`.
They run before provider, memory, and MCP resource construction; import or construction failures
raise `IrisConfigError`. The command binding is still lazy at that point. Existing environment owners
retain command/MCP preparation and failure cleanup. Empty Hook configuration creates no dispatcher.
See [Hooks](../hooks/README.md) for YAML, Python SDK, and command JSON examples.

Factory retains `run.started` / `run.finished` handlers for a later
`AgentRunner(runtime=..., store=...)`. Direct `AgentRuntime.execute()` dispatches only tool events;
it does not create logical-run events.

Ordinary tools dispatch `tool.before` after permission refresh and durable claim, then eligible
`tool.after` handlers after a known body result. Feedback commits through the existing `ToolResult`,
history message, and cursor; recovery does not dispatch handlers for saved results again.
`HOOK_REJECTED` and `HOOK_ERROR` remain tool errors but do not trigger `ToolErrorPolicy.STOP`, so the
batch can accept steer input and report the reason to the next admitted model step. Other errors,
cancellation, deadlines, and resource cleanup retain their rules. After controls use per-call slots:
serial and parallel execution first commit the allowed known prefix. The tool layer drains unknown
additional actions without changing a known body into an unknown one after successful cleanup.
The parent's dedicated subagent path continues to bypass tool Hooks.
Handlers for one event run in order, without globally serializing separate tool calls. See
[tool extensions](../tools/README.en.md) for the single-use `wrap_tool_call(call, call_next)` contract.

`iris.runtime` is the low-level inner engine for Agent lifecycle. Starting from a durable
`RuntimeCursor`, it uses a caller-provided `RuntimeCommitPort` to advance provider and tool work
until completion, waiting, budget exhaustion, cancellation, deadline, failure, or unknown outcome.
It does not create logical runs, select stores, or own public cancellation/recovery orchestration.

Use `iris.harness.AgentRunner` for complete runs. Call `AgentRuntime.execute()` directly only when
implementing a custom lifecycle owner.

Runtime always consumes the same logical request, tool definitions, and streaming events. Provider
construction defaults to Responses and also supports explicit Chat Completions. Adapters own wire
tool schemas, forced choices, and protocol-specific request measurement. Only complete successful
responses can commit assistant output or execute tools; incomplete, failed, and interrupted streams
fail the run. Runtime carries the
unsettled model usage to harness's existing FinishRun path for one atomic settlement. Summary usage
remains in the separate compaction total.

MCPTool uses the ordinary serial tool path. The shared `IrisToolOutcomeUnknownError` reaches the existing
`_unknown_tool_outcome` settlement without new stop reasons or persistence protocols. Trusted
read-only SDK failures remain ordinary ToolResults governed by ToolErrorPolicy. MCP adds no
separate cancellation watcher.

Shared assembly reads `AgentConfig.mcp` declarations and binds an `MCPManager` to the original
registry without connecting. `RuntimeEnvironment.aprepare()` prepares the command service and that
manager. `aclose()` closes independent MCP resources; only the root environment closes the shared
command service, which children borrow.
Low-level callers prepare before execute and close after all execution finishes. The environment
does not close injected providers, memory, or stores. Root runners prepare automatically and reuse
one fixed catalog and connections across runs. Harness prepares children before admission and closes
their independent resources at WAITING/completion, rebuilding on recovery.

`exec.command` and `exec.python` borrow the same root command service. A root or child that registers
only `exec.python` still receives command_environment and its system environment information.
Native assembly rejects either entry point when effective writes are denied. Python exceptions
return through the ordinary tool-result/model loop without a separate Python recovery path.
The Docker command service owns its [`DockerSandbox`](../sandbox/README.md) resource object.
Runtime still manages only the existing `CommandBinding`, with no separate sandbox lifecycle.

Assembly resolves the provider first, then lets the memory factory handle `memory.enabled`.
Disabled memory does not attach even an injected service. When enabled, injection takes precedence;
otherwise the factory builds a SQLite service with the resolved provider, model name, overview, and
generation configuration. A resolved service automatically provides Search/Fetch; write tools remain
explicit. Construction makes no model calls. Hosts can call `refresh_overview()` explicitly; root runners
with automatic generation enabled must first bind the host's shared maintenance coordinator. It schedules
idle generation across runners. Injected services keep their
own generation dependencies. The switch is fixed at construction; rebuild the Agent and start a new
session after changing it.

`RuntimeEnvironment.execution_scope` preserves ROOT/CHILD explicitly; children never register automatic
maintenance. Root runners borrow a host-owned `MaintenanceCoordinator`; runtime neither creates nor owns it.
Only after `_compact_request()` selects a real compaction range does runtime call the
optional `RuntimeCapturePort.request_capture(run_id, through_count)` with the committed message
boundary. Ordinary requests and early returns without a compressible prefix send no hint. This
synchronous port waits for neither IO nor memory models and leaves `RuntimeCommitPort` responsible for
durable execution facts. Harness owns background capture/flush/dream and shutdown. Compaction need not
wait for newly generated memories; successful compaction adopts only the overview already published.

Runner supplies the lifecycle `source_id` to ToolBridge, which forwards it through existing tool
metadata without querying lifecycle. Memory writes identify events by source, Run, and call ID, so
repeated IDs across sessions or independent lifecycle stores cannot be misassociated. Low-level calls
without a bound source do not masquerade as captured Runs.

## Dependency direction

`iris.providers.CompletionProvider` must implement both `complete()` and synchronous
`estimate_input_tokens(request)`.
The latter estimates the complete request after model options and tool definitions are applied. Custom
providers and test doubles use the same contract. Compaction configuration is carried by
`RuntimeEnvironment.agent_config.compaction`; no separate environment field is needed.

```text
AgentRunner -> AgentRuntime.execute -> RuntimeCommitPort
     |                                  |
     +------------ LifecycleStore <-----+
```

- `RuntimeFactory` assembles context, provider, tools, workspace, optional memory, and a host context source.
- `RuntimeEnvironment` contains engine live dependencies, not session/lifecycle stores or an
  interaction service.
- Runtime never imports harness or writes SQLite directly.
- Exact session, checkpoint, tool claim/result, and interaction writes come through the commit port.
- Commit, reservation, and claim DTOs are frozen dataclasses carrying validated in-process facts;
  wrapping a commit does not rescan its cursor. Full durable cursor parsing remains at load/recovery.
- The optional `RuntimeSteeringPort` supplies transient input only at safe boundaries for the
  current activation; it owns neither a queue nor persistence.

## Low-level contract

With `todo.enabled`, the admitted model step reads the session Markdown and adds a required
`iris.todo` contribution, even without a host source. Compaction and summary retries reuse that
snapshot; the next model step refreshes it. Malformed Markdown is model-visible diagnostic data;
read or template failures retain `TODO_ERROR`. Host sources must not use the reserved `iris.todo`
key. See the [Todo documentation](../todo/README.md) for file and editing rules.

```python
result = await runtime.execute(
    activation,
    commits=commit_port,
    cancellation=cancellation_signal,
    steering=steering_port,  # optional; omission preserves existing behavior
    stream_sink=stream_sink,  # optional; enables in-process live events
)
```

`RuntimeActivationInput` carries run/activation/session identity, `start | resume | recover` kind,
frozen `RuntimeExecutionOptions`, and a JSON-safe cursor. `RuntimeActivationResult` is an engine
fact only; the owner must reload the final `RunResult` from durable storage.

Every activation carries the original `run_input` (`str | list[DataBlock]`) and
`initial_session_message_count` captured when the run was created. In `before_input`, the engine
prepares the initial window, BCI, and user input,
then saves the window and input atomically through `commit_run_input()` before entering `before_model`. This
does not consume a model reservation or increment the step index. BCI is built only during input
preparation; later steps and recovery after the input commit replay history without appending or
rendering it again. Checkpoint version 4 requires `visible_tool_names` and `todo_reminder_step` in the cursor and rejects
older checkpoints without inferring their input state or originally visible tool set.

`RuntimeCommitPort.record_compaction_usage(TokenUsage)` independently records each summary
response's usage. `commit_compaction(RuntimeCompactionCommit)` atomically replaces the summary
projection and context window against the session revision used to select its range. It advances session/checkpoint
revisions while preserving raw messages, the cursor, and the pending main-model reservation.
Every `before_model` checks the full input. Actual LLM summarization follows the main-step
reservation and does not consume an additional model-step budget slot.

### Dynamic host context and selection

`RuntimeFactory.from_config()` and `from_config_path()` accept optional `context_source=`; see
[`iris.context`](../context/README.en.md#dynamic-host-snapshots) for the protocol and example. At each
`before_model`, runtime collects once after model-step reservation and cancellation/deadline checks.
Unadmitted steps do not collect. The scope carries session/run identity, step index, workspace, and
the text projection of original `run_input`, empty for image-only input. The next step and recovery
at `before_model` recollect; children do not inherit
the parent's source.

Collection uses the run's remaining deadline. Budget expiry returns `DEADLINE_EXCEEDED`; ordinary
source exceptions, including a source-raised `TimeoutError`, end the activation with `IrisContextError`
without reusing old values. Cooperative cancellation and task cancellation keep the existing control
paths. Supplying a source with `context_policy.enabled=false` raises `IrisConfigError` during assembly.

The complete snapshot becomes one `runtime_snapshot` user message after history. Without a source
and with Todo disabled, no message is added; an empty snapshot explicitly means no current entries.
It changes neither the stable system
message, original task, archived BCI, nor durable history, and is not summary material. Hosts preserve
content needed for later exact recall through tool results or files.

All contributions remain below the pressure threshold. Under pressure, runtime first removes
explicitly `required=False` tail contributions, then folds duplicates and shortens old tool bodies,
then removes optional deferred definitions if needed before LLM compaction. Required entries remain. Lower
priorities are removed first; ties remove later entries first. Each change remeasures the complete
request, including static context, history, the snapshot, model options, and tool definitions. The model
does not decide from text semantics which host constraints may be dropped.

Optional contributions are selected only once in the step's initial request. Candidate summary cuts,
summary retries, and the final post-compaction request reuse that set without refilling newly freed
space. The next step collects and selects again. Dynamic snapshots, optional selection, and LLM
compaction still work with `include_tools=false` or an effective `tool_choice` that disallows recall;
tool-body reduction follows the recall conditions below.

### Deferred tool definitions

`context_policy.deferred_tools` is off by default. When enabled, shared assembly registers
`tool_search` and marks MCP definitions deferred; Python tools keep their author's declaration.
MCP still prepares its complete catalog. Existing eager tools, `context_read/search`, and `load_skill`
stay visible. Search uses the existing local BM25-like ranker; see
[tools](../tools/README.en.md#human-tool-middleware-breaker-and-discovery) for inputs and results.

The store incrementally maintains session discovery, successful use, latest-search order, and
first-result protection as messages commit. [`_tool_context.py`](./_tool_context.py) consumes that
projection without rescanning raw history on each step. Facts originate in committed results'
`metadata.extra.context_revealed_tools`, not search text or summaries. Only committed successful search results reveal tools; later calls in the same
batch cannot use newly discovered names. The next `before_model` selects their logical tool definitions
with full parameter JSON Schema. Candidates must still exist in the registry and satisfy
the static base view: deny wins, only the host's original allow can bypass group filters, and search
never changes the shared allow set.

Eager tools and explicit host base allow entries are required. After model configuration and
request_options are merged, a tool forced by effective `tool_choice` is also required, including
an unsearched deferred tool. Aliases resolve to canonical names. Missing or base-excluded targets
raise `IrisConfigError` instead of producing a forced request without its target definition.
`include_tools=false` or effective `tool_choice="none"` includes no tool definitions.

Optional candidates prioritize the latest search's rank, then recent successful use, recent
discovery, and canonical name. Until an assistant main response commits after a search batch, the
first candidate from every successful search in that batch is protected for the next opportunity to
use it. A subsequent main response, including a final text answer, consumes that protection;
uncommitted responses and summaries do not. Other candidates are removed in reverse order after
optional host contributions, remeasuring the complete request each time. Required and protected
tool definitions that still exceed capacity follow existing compaction/capacity errors rather than being
dropped to evade the budget.

Priority selects membership; tool definitions retain registry order. After initial selection, the step reuses
the same set during budget planning, summary retries, and post-compaction requests. Removing a tool definition
does not erase discovery facts: the next step can reselect it, and another search can raise its rank.
Recall-dependent body reduction still requires callable `context_read` in the final request.

The final canonical names become immutable `RuntimeCursor.visible_tool_names`, committed atomically
with the assistant calls. New-response preflight, batch continuation, HITL, and recovery use that set,
while retaining current base filters and permission refresh before execution. Undisclosed names
return `TOOL_NOT_ALLOWED`; another session's search cannot change a waiting batch. Partial progress
retains the set and leaving `tool_batch` clears it. Batch recovery does not recollect the source or
rerun selection. Forks inherit discoveries only from their copied history prefix; children use
their own configuration, history, and searches.

### History projection and summary construction

Input preparation first calls `load_session_header()`; an existing window or absent memory service
requires no history read. Each main step calls `load_model_context(include_tool_discovery=...)` to
read one consistent snapshot: summary, uncovered suffix, and the current run's protected input,
latest archived steer, and BCI before the summary boundary. Steps with deferred disclosure disabled
skip discovery JSON reads; message commits still maintain the projection. Internal `compaction.py`
uses this effective range and relocates protected anchors as candidate summary boundaries advance.
Projection orders the summary, covered anchors, and uncovered raw suffix.
The assembler places fixed system and static memory before history. BCI is marked with
`context_kind=before_current_input`; Search/Fetch results are ordinary tool history and are not
pinned. A single `<summary>` wrapper is added only in the projection; summaries never append to raw
history. Cuts keep each assistant tool
batch and its results together. Recent retention is a soft target: an oversized group can be summarized
while retaining smaller recent groups, or leaving an empty suffix. Completed steps within the current
run are eligible too.

Images follow their messages rather than disappearing after one model call. The current run's input,
latest steer, and retained tail keep their original `ImageBlock` values; covered anchors are restored
once. Complete tool groups, typed assistant content, and attached metadata are retained or removed
together, without runtime interpreting protocol replay fields. If retained images still exceed the
budget, compaction fails through the existing path, preserving history and the last coverage boundary
rather than dropping or degrading images.

With the default `context_policy`, offloaded tool results receive
`result:<message_index>:<block_index>` references before history projection. Indices refer to original
history: suffix positions start at the persisted coverage boundary and prefix anchors retain their
absolute positions. A summary does not renumber them. This copy-on-write view does not persist
the retrieval notice in durable messages. Notices append a separate `TextBlock`, keeping existing
data blocks in order. Notices and `context_read/search` tool definitions both enter full
request estimation.

[`_context_projection.py`](./_context_projection.py)'s `project_context_request()` first replays adopted
bodies. At the 80% trigger it removes optional tail context, then folds duplicates and shortens old
observations toward a 60% target. An exhausted batch below the trigger is also accepted. Optional
deferred definitions are removed only if pressure remains. If that still fails, new body candidates
are discarded and compaction receives the selected tools and existing fixed view. Each replacement
must reduce the full request estimate. Artifacts still handle individual large outputs.

- Eligibility comes from saved `metadata.extra.context_retention="observation"`, not today's tool
  registry. Errors, unclosed calls, keep results, user/assistant text, summaries, and task anchors are
  not shortened.
- The latest two closed tool batches remain verbatim by default. Each batch contains the assistant's
  calls and all their results; ordinary messages do not count. This protection applies only to
  deterministic reduction and does not add a hard retention requirement to LLM summarization.
- Exact equality uses the saved canonical tool name, key-sorted JSON arguments, and complete inline
  text projection. The newest representative and recent protected batches remain full; older copies receive
  their own original-result refs. Changed results, artifact previews, and paths
  are not equality evidence, and comparison does not read large files. Every tool call still executes
  and every call/result remains present.
  Results containing `ImageBlock` never participate in text deduplication, even when their text or
  image paths match.
- Older-result previews default to 512 body characters: a 384-character head and 128-character tail.
  Notices and refs also count toward the request. Existing offload previews can be shortened, but
  representatives retained for actual duplicate folds are not shortened again. Shortening replaces
  only text while preserving images and their relative order; complete candidate measurements still
  include visual cost.

New reductions require a visible `context_read` tool definition and an effective `tool_choice`, after combining
model configuration with per-run request_options, that permits calling it. It is skipped when
`include_tools=false`, `tool_choice="none"`, the read tool is hidden, or a different tool is
forced. Forcing `context_read` itself still permits reduction. Existing projections are always replayed;
policy and preview settings govern new batches. Existing LLM compaction remains available.

Planning returns `ContextProjectionResult(measured, snapshot, additions)`. Before the main request,
`commit_context_projection(RuntimeContextProjectionCommit)` stores new records in the window and
advances session/checkpoint revisions without changing cursor, reservation, or usage. Adopted bodies
remain fixed across later runs and restart; forks initialize their own window. Summary candidates
only call `replay_context_request()`. Successful compaction removes covered records and retains tail
records. Summary material remains the unpruned archived text, with existing artifact previews and refs.

New summaries consume only the newly covered portion of the raw suffix. Capture uses the complete
message count, not the suffix length. Public full-history and recall APIs retain their meaning.
Without a summary the suffix remains the whole history. Fork still copies and returns the complete
cutoff prefix once, initializes discovery from that prefix, and excludes later parent discoveries
and the parent's execution checkpoint.

`_compaction_summary.py` first replaces top-level and tool-result images in a summary copy with text
references containing the name, original/model paths, MIME types, dimensions, and message/result
position. Original image blocks remain unchanged. It then serializes text blocks, call arguments,
result text, and required error/artifact references in order. Large blocks carry character coverage
markers separately from execution status.
Each batch is measured with the current working summary; unprocessed fragments are never dropped.
Summary requests contain text only, without reading image files or carrying data URLs, base64, or
protocol replay metadata from the original messages. Image markers establish existence and location,
not visual details. Summaries retain conclusions already expressed in text without inventing missing
image details, so the summary model does not need vision support.
Record headers include original `message:<index>` and `result:<message_index>:<block_index>` refs;
summary instructions ask the model to preserve refs needed later. Reads use the harness-provided
context access port, without runtime reading the lifecycle database or rerunning historical tools.
Complete record prefixes use exponential probes followed by binary refinement, with character splitting
only for the next record when needed. This avoids recounting every growing prefix. Every returned batch
is measured as a complete request; selection does not promise maximum packing or cache working summaries
across batches. Cut-point planning reuses identical empty-suffix estimates without changing message-group
boundaries or the recent-history target.
Summary instructions use the project's `compaction.j2`; its seed requests seven Markdown headings
in the conversation's primary language. Edit project templates to change instructions and output
format; `prompts.root` selects the template directory.
Iris still supplies the previous summary and current history batch through `compaction_input.j2`.
Each complete compaction takes a fresh snapshot from `RuntimeEnvironment.prompt_source`, freezing
both entry points and their dynamic include/import/extends dependencies in memory. All batches,
budget estimates, and retries share this source; the next compaction adopts edits. Instructions
still have leading and trailing whitespace stripped. There is no heading parser or format-repair
loop. See [prompts](../prompts/README.md) for source configuration.

Snapshots use the shared `iris.utils.TemplateRenderer` in-memory source support. Autoescape
is disabled by default, preserving JSON, quotes, and `<>&` in summary inputs. Runtime converts template
loading and rendering failures to `IrisContextError`, retaining the `context` error source.

Summary requests reuse effective main-model options but override streaming, tools, response schema,
output cap S, and `num_retries=0`. Candidates stay in memory until all batches finish and the caller
commits them. Only complete nonempty text is accepted. `IrisContextCompactionError` uses the existing
`context` source with `CONTEXT_COMPACTION_*` codes.

If the full input still reaches 80% of usable input budget B after deterministic selection and reduction, runtime
selects a new summary prefix. With no new prefix, an input no larger than B continues directly.
When summarization starts, each returned response's
`RunUsage.compaction` is recorded before its body is checked. After all batches complete, the full
main request must fit within 80% and be strictly smaller than before to commit the projection.
Summaries never enter the main response's message delta or consume another reservation.

One operation deadline, 300 seconds by default, covers every batch and retry. Each request also
honors the remaining run deadline and any shorter request timeout. Only the failed batch gets one
retry for connection, timeout, or rate-limit errors. Runtime refreshes the remaining run deadline
before the main call; it never extends the original deadline. Cancellation keeps its existing
meaning, and queued steering waits for the existing main-response/tool boundary.

Once compaction starts, failure ends the current run while preserving raw history, the last
committed summary and window, and recorded summary usage. Recovery after the projection but before a main
response uses the new summary, committed window, and the same pending reservation. WAITING first resumes its tool
flow; `outcome_ready` only settles. Actual main-provider overflow has no extra compact-and-retry path.

Cursor positions are `before_input`, `before_model`, `tool_batch`, and `outcome_ready`.
`before_input` prepares and commits the input group before model reservation. A response without tools
first handles real steering, then may schedule one Todo check when pending items or a diagnostic
remain and the run has time and model-step budget. That transition commits only the assistant and
records the next `before_model` index in the required `todo_reminder_step` cursor field. Otherwise it
commits as `CheckpointResumability.OUTCOME_READY`. Checkpoint v4 requires the field explicitly;
new runs initialize it to None. Recovery and tool transitions preserve the target. Only that step
adds the check to the required Todo contribution. `ModelStepReservation.remaining_model_steps`
projects accepted Run usage: the number of additional steps available beyond the admitted one.
Reusing the last prepaid step is valid with zero remaining steps. Tool effects require a durable claim
before execution and a durable result afterward. If an effect cannot be proven after claim, the
engine returns `TOOL_OUTCOME_UNKNOWN` and never replays it.

When the model returns a tool batch, runtime commits the assistant, all prepared facts, and the
initial tool cursor before advancing in original order. It commits ordinary call results before
atomically suspending the waiting checkpoint and interaction at the human gate identified by the
current `next_tool_index`. Resume does not repeat the committed prefix. Human responses bind to
that durable subject. If dynamic permission changes to ALLOW while waiting, an approval can
execute; if it changes to DENY, approval produces a permission error. User rejection remains
`USER_REJECTED`, and permission is still refreshed before execution.
Tool facts reuse a human request's existing call fingerprint when available; otherwise runtime
computes it from the exact arguments and workspace.

Tool execution uses `ToolBridge.preflight()` to produce a plan, then guarded
`execute_prepared()`. Tool results share the `ToolResult.to_msg()` projection into history.
Ordinary tools and child continuations share the executor's final output handling, retaining the
complete artifact reference while limiting model-visible text.

## Context preparation diagnostics

Each admitted `before_model` preparation owns a `ContextPreparation`, correlated with its configuration
snapshot, session/run/activation, step, and `preparation_id`. On leaving preparation, the existing stream
sink receives one read-only result: `ready` on success, `failed` on failure, or `cancelled` on cancellation
or deadline termination.

`ContextStage` records actual measurements for assembly, deduplication, optional context/tool selection,
old-result previews, summaries, and the final request. `ContextDecision` explains retained, replaced,
removed, or summarized sources and their reasons. Stage outcomes distinguish `applied`, `skipped`,
`candidate`, and `rejected`; a planning candidate is not a committed change. The final snapshot includes
selected tools, contribution keys, protected references, and estimated input tokens. Recording adds no
estimator calls or model requests.

These facts do not enter checkpoints or control execution and recovery. `RuntimeEventSink.emit()` now
accepts `RuntimeStreamEvent | ContextPreparation`; custom sinks must handle both types. Diagnostic
publication failures only produce a log and do not change business results. Coverage lives in
`tests/runtime/test_context_diagnostics.py`.

## Optional live streaming

Summaries always call `complete()` directly and expose neither summary text nor summary model
stream events to the host. Runtime emits `context.compaction.started` only for a new prefix,
`context.compaction.completed` after the projection commits, and then the main `model.step.started`.
An unfinished operation emits `context.compaction.failed`; the terminal run result explains the
cause. These statuses reuse existing identity fields without a separate payload model. Durable
`context.compacted` remains in event history.

`stream_sink=None` preserves the complete-only path exactly: runtime continues to call
`CompletionProvider.complete()` with `stream=False`, overriding `request_options`. With a synchronous
`RuntimeEventSink`, runtime
uses the structural `iris.providers.StreamingProvider` capability to detect `stream()`.
Missing capability fails with `PROVIDER_STREAM_ERROR/provider`; runtime neither falls back to
`complete()` nor fabricates tokens.

The streaming path copies the trusted request with `stream=True` and direct-pulls the provider
async iterator. Runtime emits `model.step.started`, then synchronously wraps each
`ModelStreamEvent` as `model.event`. Partials, usage, and provider terminals remain live facts.
Only the complete `LLMResponse` carried by `response.completed` enters the existing `to_msg()`,
steering, tool-preflight, and `RuntimeModelStepCommit` path. A failed/cancelled terminal or EOF
before a legal terminal commits no assistant message, history, checkpoint, or tool call. Runtime
explicitly closes the typed provider iterator on terminal, EOF, failure, or cancellation; cleanup
failures produce a warning only. Provider completion does not imply that the durable commit succeeded.

Tool live events preserve the existing effect gate. Runtime emits `tool.preparing` only for a
complete `ToolUseBlock` before preflight; it emits `tool.started` after permission refresh,
activation fencing, and a successful durable claim but before middleware/body; it emits
`tool.completed` with the complete `ToolResult` only after ordered `commit_tool_result()` succeeds.
Parallel tool bodies may finish out of order, while completed events retain model ordinal order.
Ordinary `RuntimeStreamEvent` publication does not await the sink, create a queue, or catch custom sink
errors; the harness-owned sink isolates publisher failures. Context diagnostics use the separate
best-effort publication boundary described above.

## Runtime steering

A custom lifecycle owner may pass an activation-scoped `RuntimeSteeringPort` to one `execute()`
call. `claim(run_id, activation_id)` returns at most one `SteeringInput` per safe boundary. This
frozen model contains only a non-empty `submission_id` and a `Role.USER` message. Runtime creates
no queue and writes claim state to neither the cursor, checkpoint, nor store.

Runtime claims only at two boundaries:

- after producing a no-tool assistant response and before `commit_model_step`; a successful commit
  puts the assistant and steer user message in one delta, advances to the next `before_model`, and
  uses `SAFE` resumability;
- after the final ordered tool result is known and before the final `commit_tool_result`; a
  successful commit puts the tool result and steer user message in one delta and retains the
  existing next-`before_model` cursor.

Runtime never claims between tool results, while a provider or tool effect is in flight, during
HITL waiting, at `outcome_ready`, after cancellation or deadline, or for a STOP terminal error.
There is no `await` between claim return and the synchronous commit plus `acknowledge()` / `fail()`:
only commit success is acknowledged, while a commit exception fails the submission with
`commit_failed` and propagates unchanged. Callback exceptions are logged and cannot replace the
durable result. Passing `None` or receiving `None` from claim preserves existing cursor, message
delta, resumability, and outcome semantics.

## Bounded tool concurrency

Under `RETURN_TO_MODEL`, runtime groups consecutive calls that are both read-only and declared
concurrency-safe into an internal window of at most 8 calls. Eight is a private implementation
bound, not a YAML, `RuntimeExecutionOptions`, or environment setting.

Only consecutive candidates share a window. STOP, HITL, preflight results,
WRITE/EXECUTE/NETWORK/MCP/AGENT calls, unsafe calls, and classification failures are serial
barriers; later calls cannot start across them. The batch reuses its first typed tool plan. Before
entering the body, each child refreshes permission and records its own exact durable claim without
repeating schema validation. Bodies may finish out of order, while result
messages, cursors, session history, checkpoints, and committed events advance only as the original
ordinal prefix. The order of multiple `TOOL_CALL_CLAIMED` telemetry events is not contractual.

A control interruption commits only the known `ToolResult` prefix before the first unknown body or
hole; a later in-memory result never skips that hole. Any uncommitted durable claim makes eventual
cancellation, deadline, or program interruption fail closed as `OUTCOME_UNKNOWN`, including
read-only calls. Runtime cancels and drains the children it created before a parent-task or
infrastructure exit completes.
Cooperative cancellation uses `iris.exceptions.IrisCancellationRequestedError`; runtime converts
it into an activation outcome rather than an ordinary tool error.

Ordinary async callables, custom async `BaseTool` implementations, and THREAD callables share
`ToolExecutor`'s body cancellation bridge: the signal cancels the body task and waits for cleanup.
A completed result or a normal return after signal-driven cancellation still enters existing
postprocessing and commit paths. External cancellation, timeout, or sibling cancellation also drains
the body and commits known results in ordinal order before propagating cancellation or settling the
deadline. `asyncio.timeout().expired()` preserves elapsed tool timeouts even when finite IO returns
normally after cancellation. Missing results retain unknown-outcome semantics.
Each call has a separate control slot. Cancellation in the post-processing part of `wrap_tool_call`
preserves the known downstream result for finalization and commit before Runtime handles the control.
The parallel window also stops and drains siblings when a returned result carries a control or cleanup
error. The first completed batch selects the lowest ordinal stop cause; cancelling siblings does not
turn that cause into SDK cancellation. Pending controls prevent claiming batch-end steer input.
Coroutines that suppress `CancelledError` and INLINE blocking may still delay exit.

Concurrent file reads share one `ReadFileState` identity. Workers only return immutable
observations, which the event loop merges. The checkpoint snapshot taken after the window settles
contains the combined records, so a later serial write barrier can retain stale-read checks. A raw
checkpoint dictionary is parsed once by `ToolBridge.restore_read_state()`; runtime then carries the
typed state and snapshots it directly.
Built-in write/edit jobs use a snapshot of immutable records, complete their local IO in a worker,
and merge only the returned file observation on the loop. Artifact normalization and writing also
run in workers. These finite local operations recover the actual result before ending the wait.
Synchronous callables remain inline by default; only explicit `CallableExecutionMode.THREAD`
placement moves a blocking body to a worker. Threads cannot be safely forced to stop. Cancellation
or timeout stops only the async waiter; when a claim remains unresolved, runtime settles as
`OUTCOME_UNKNOWN`, and the late result cannot advance history, cursor, checkpoint, or events.
Thread placement does not promise CPU speedup. NETWORK/MCP and write calls execute serially outside
this window. The window schedules only eligible read-only calls, using per-call durable claims and
ordered result commits.

## Command deadlines and stop facts

Command tools declare `ToolTimeoutOwner.TOOL` and own their command deadline and process cleanup.
Runtime passes the raw tool timeout without wrapping execution in its generic tool timeout; the
outer owner still handles the run deadline. A shared `CommandStopSlot` retains the current call's
receipt and cleanup error. Terminal/unknown exits pass live receipt fields to harness. Known results
commit first; `RuntimeActivationResult.cleanup_error` accompanies the original cancellation, deadline,
or failure outcome so harness retains that settlement intent. Raw SDK task cancellation still raises,
leaving unconsumed command slots available for harness cleanup. Accepting the result and returning to
the model releases the slot. Controls and receipts never enter history or checkpoints.

## Memory overview windows and model-directed reads

When an effective memory service exists and a session's `context_window` is `None`, runtime calls
`MemoryService.aload_overviews()` once in
configured `read_namespaces` order. Selection uses the complete pending request, including this input's
BCI/user messages. The overview, input, and checkpoint commit together before the provider call.
An explicit empty window is already initialized. With a service, later runs, tool loops, steer, HITL,
and recovery after the input commit reuse saved text. A new session or successful compaction adopts current
overviews. Fork starts the target with `context_window=None` and adopts on its first input.

The shared request builder uses `system_addendum` for one runtime environment section followed by
the adopted memory overview. The environment always states the host OS; agents explicitly registering
the command tool also receive the command mode, command OS, and shell. Both sections count toward
the final system length limit and remain outside BCI and history.
When `RuntimeEnvironment.memory_service is None`, only the overview is omitted, even if the session
retains a previous overview. Ordinary requests and recovery
do not read or rewrite that window or advance the session revision just to suppress it. Static memory,
BCI, and ordinary history, including prior tool results, remain available. Successful compaction
commits the new summary, clears the overview, and retains uncovered fixed result projections in the
existing transaction. Failure preserves the previous
summary and window, while subsequent requests without a service continue to omit the overview.

`full` includes core facts and knowledge scope; `navigation` includes only knowledge scope.
All namespaces, status warnings, actual tool guidance, and wrappers share
`floor(compaction.input_budget_tokens * memory.overview.system_budget_ratio)`, with a default ratio
of 2%. Cost is the provider's estimate difference between the same complete request with and without
the overview. Existing system text, static memory, history, and tool definitions are not charged twice.
If full exceeds this allowance or a reducible system/request limit, selection tries all knowledge
scope together. If that still exceeds the allowance, it reports a capacity error without dropping
namespaces or adding a third fallback. Existing compaction handles ordinary history capacity.
The dedicated full/base allowance difference uses matching, unpruned history. Post-compaction window
adoption also puts the same selected snapshot and tool definitions in both requests, so released tool-body tokens cannot
change the measured overview cost. After window selection, the actual main request passes through
projection, including newly adopted post-compaction windows, without
reselecting dynamic contributions or tools.

The internal `MeasuredRequest` carries an exact request with its complete input token estimate.
Request assembly appends the dynamic snapshot once before measuring; changes to bodies, tool definitions,
or overview text produce a newly measured candidate. Unchanged projection, the compaction entry,
and cut-point selection reuse the existing number, so a low-pressure main step measures once.
Window adoption returns the selected unpruned request and its estimate directly to projection,
without rebuilding or recounting it. Navigation requests that still exceed the total input budget
continue to compaction. This passes one candidate's result through helpers without a cross-request
cache or replacing complete estimation with the sum of individual tool costs.

[`memory_context.j2`](../prompts/memory_context.j2) owns overview instructions, headings, and wrappers.
It uses the construction-time `RuntimeEnvironment.prompt_snapshot`; Python supplies current overview and available-tool
data. Window budgeting still measures the complete request containing the rendered text.

`ContextBuilder.build(system_addendum=...)` appends the adopted overview after system-template output,
within the system character limit and outside message history. Static `context.yaml` memory keeps
its original position. Successful compaction commits the new summary, adopted window, checkpoint,
and event together, and the next main request uses that window immediately. Failure or cancellation
preserves the previous window.

Instructions use the overview for navigation. Questions about past facts may search even when the
overview is absent or omits the topic. Search/Fetch read current records without an overview topic
restriction. Guidance lists
only enabled `memory_search`/`memory_fetch` tools and respects `include_tools`; Fetch alone reads known
IDs. Window guidance stays fixed while execution uses the current registry and permissions.
Search/Fetch results follow ordinary tool-history and compaction rules.

Window guidance asks the model to verify which entity and conditions each fact applies to; merely
mentioning an entity is not enough. It stops when snippets suffice and searches again only for
missing necessary information. The Search tool description owns parameter semantics: ordinary
query terms use OR, with optional `required_terms` phrases. `has_more` does not require exhausting
candidates. Fetch supplies missing body text or source metadata and can recheck a known ID's current
value. This adds neither automatic retrieval nor a fixed number of searches.

A configured SQLite service loads all namespace publications in one worker job. Runtime does not
consume late results after cancellation. Only explicit host calls to `refresh_overview()` generate
an overview; adoption does not generate one.

## Factory

Internal Sub Agent adapters on `ToolBridge` provide raw-only continuation preparation and dedicated
execution. The bridge alone builds `SubagentParentCall` from the existing run/call IDs. They neither
read the store nor add context identity or change ordinary file read state; the lifecycle caller
owns parent-loop integration. Before either batch preflight, runtime checks exact links or stored
outer responses and prepares those calls without permission checks while preserving model order.
Subagent remains a serial boundary under existing concurrency rules. Linked WAITING/terminal
outcomes use commit-port rebind/finalize without a parent effect claim. ACTIVE and WAITING paths
share tool-result cursor projection; WAITING delegates only final result normalization.
Harness owns the special branch's absolute timeout from child admission; runtime does not apply
ordinary tool timeout. After the child await, runtime checks parent cancellation/deadline before
rebind/finalize. Only fresh dispatch emits `tool.started`; linked recovery retains the logical start.

Internal `_assembly.py` assembles context, skills, providers, and tools. ROOT registers `subagent`
only with a preloaded routes/port bundle; CHILD always excludes it. The boundary resolver selects
the narrower parent/child workspace, rejects disjoint roots, and combines the actual parent policy
with the child's default policy. Configurations using `tools.subagent` require
`AgentRunner.from_config*()` rather than low-level `RuntimeFactory.from_config*()`, since delegation
needs the complete lifecycle owner.

The factory accepts `context_access: ContextAccessPort`, defined in
[`iris.tools.context_access`](../tools/context_access.py). The default `context_policy.enabled=true`
requires this dependency; missing access raises `IrisConfigError` during assembly. Complete
`AgentRunner` construction supplies it automatically. Low-level callers implement the port or
explicitly set `context_policy.enabled: false` to omit context read tools. In this example the host
supplies both `provider` and `access`:

```python
from iris.runtime import RuntimeFactory

runtime = RuntimeFactory.from_config_path(
    "agent.yaml", provider=provider, context_access=access
)
```

The factory never reads or creates a lifecycle database. Harness composition interprets the
`session` section of `agent.yaml`; the low-level factory has no persistence side effect from it.

`goal.enabled` also requires the complete `AgentRunner`; the standalone factory rejects it.
ROOT assembly receives a harness-owned `GoalService` and registers `get_goal` / `report_goal`
before creating the tool view. Both are non-deferred with `keep` result retention; name conflicts
become `IrisConfigError`. GoalContextSource composes the host source, collecting it once per main
model step and preserving each contribution's required/priority fields. The required Goal contribution
uses the existing request budget. The execution loop still consumes ordinary tools and snapshots,
without owning Goal transitions or cross-run continuation. Disabled Goal drops an injected service;
explicitly enabling it in CHILD is rejected, and default children do not inherit the parent's Goal.
See [goal](../goal/README.md). Each step reads the same goal's latest full objective and revision;
an old Goal run never receives a replacement objective. Required text that cannot fit follows the
existing context-budget error path rather than being truncated. report_goal only emits a claim in
an ordinary ToolResult; terminal settlement determines state. Main-model completion is not independent verification.

The factory resolves `permissions.workspace` before constructing base context and user-declared
tools. With `skills.enabled: true`, it takes one project-level discovery snapshot against that
workspace. A non-empty result adds the `available_skills` system slot and registers `load_skill`
from the same registry before creating `ToolRegistryView` / `ToolExecutor`. Disabled Skills and an
empty result bypass both additions exactly, preserving the previous context/tool shape. A factory
or runtime instance does not refresh the snapshot automatically.

`RuntimeEnvironment.skill_registry` retains that shared registry.
`load_skill` reads the current text at the registered path each time and returns its first 1000
lines, including frontmatter, without parsing it again. File edits require no new run. Rebuilding
the runtime refreshes catalog names, descriptions, and paths; an old catalog description can
therefore coexist with a new description in the returned file.

A `skills.root` escape, missing `skills.require` entry, or name/alias collision between
`load_skill` and a user tool becomes an assembly-time `IrisConfigError` and fails closed. See
[`iris.skill`](../skill/README.en.md) for the full contract.

## Public API

Package exports cover `AgentRuntime`, factory/environment,
`RuntimeEventSink`, `RuntimeStreamEvent`, `ContextPreparation`, `ContextStage`, `ContextDecision`, assembler/tool
bridge, `RuntimeSteeringPort`, `SteeringInput`, and activation/commit-port contracts. Use
[`iris.harness.AgentRunner`](../harness/README.en.md) to start, recover, cancel, and read complete Runs.
Import `CompletionProvider`, `StreamingProvider`, and `streaming_provider_for()` from
`iris.providers`; runtime does not re-export provider protocols.

## Verification

Targeted body-reduction coverage lives in `tests/runtime/test_context_projection.py` and
`tests/harness/test_context_pruning.py`, checking pure request projection and actual execution,
original-history preservation, and recall respectively.
Dynamic collection and selection are covered by `tests/runtime/test_context_source.py`,
`tests/runtime/test_context_selection.py`, and `tests/harness/test_context_source_integration.py`,
including steps and recovery, budget ordering, and runner wiring.
Deferred tool definitions are covered by `tests/runtime/test_deferred_selection.py` and
`tests/harness/test_deferred_tool_context.py`, including discovery ranking, forced tools, session
isolation, and batch recovery.

```bash
uv run pytest tests/runtime
uv run ruff check src/iris/runtime tests/runtime
uv run mypy src/iris/runtime
```

Guides and reference (Chinese): [Architecture](../../../docs/design/architecture.md) · [Context engineering](../../../docs/design/context-engineering.md) · [Runtime and session reference](../../../docs/reference/runtime.md).
