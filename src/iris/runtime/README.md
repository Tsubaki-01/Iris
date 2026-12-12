[English](README.en.md)

# `iris.runtime`

`RuntimeFactory.from_config()` / `from_config_path()` 接收 `observability=`。完整服务注入优先于
Agent YAML；未注入且 `observability.enabled=true` 时，唯一共享装配从 `get_config().observability`
读取导出配置并自建服务。禁用不新增全局配置初始化要求，主 provider 保持原对象。
主模型与新建 Memory 各自只包装一次 raw provider；`RuntimeEnvironment.observability` 和工具
执行器借用同一服务。`owned_observability` 仅记录自建者，MCP、command、decision 收尾后关闭，
既有资源关闭失败仍会执行；同步装配失败也释放未交接的自建服务。直接使用 factory 的宿主
须调用 `await runtime.environment.aclose()`；外部注入服务由宿主最后关闭。
每次 cursor 推进都以当前 `cursor.step_index` 绑定步骤关联，覆盖请求准备、主模型与工具，
恢复直接采用恢复后的索引；退出时还原宿主关联，不新增 step span。`iris.context.prepare`
覆盖动态 context/Todo 收集、请求选择和压缩，在主模型网络调用前结束。实际摘要调用使用
`compaction` purpose，主模型 complete/stream 使用 `main`；重试仍由现有业务 owner 决定。
未进入 executor 的预检结果、人工回答/拒绝和 HITL 挂起只记录 `iris.tool.decision` 事件，
携带已有调用身份、实际错误 code 和可用 interaction ID，不创建工具执行 span。工具区间
由 executor、activation 与恢复控制由 harness 负责；runtime 不新增状态存储或观测调度器。

原文捕获通过 `RuntimeCapturePort` 的 `request_capture(run_id, through_count)` 提示宿主，
由 `RuntimeEnvironment.capture_port` 注入。Runtime 不知道该事实提示会写入 Memory、
项目经验材料或两者；捕获进度、终态资格、学习调度和锁由各自 owner 处理。

`compaction_prompt_descriptions()` 提供摘要模板的代表变量和自然语言输出说明；
`compaction_input` 的代表输入与真实请求共用同一变量投影，自动修订不改变摘要协议。

`RuntimeFactory.from_config()` / `from_config_path()` 接收可选 `prompt_source=`。
未注入时，共享装配在解析 workspace 后按 `prompts.root`（默认 `.iris/prompts`）补齐
项目命名模板，再构造 Memory、Skill 与其他消费者；注入来源直接使用，child 借用 root
的同一来源。已有正文不会被覆盖，运行时缺失模板不会回退包内种子。
`RuntimeEnvironment.prompt_source` 保存来源，`prompt_snapshot` 保存本 runtime 构造时采用的正文。
Goal、Todo、Memory context、Skill 用法及 Decision 指令随新 runtime 采用修改；领域数据仍按原时机读取。
自定义 system/context 的入口及全部可加载依赖也在装配时固定，slots 每次渲染仍可变化；
独立 `ContextBuilder` 与 `TemplateRenderer.render_file()` SDK 继续读取文件更新。

`RuntimeFactory.from_config()` / `from_config_path()` 与 Runner 共用 `decision_client=` 注入入口。
shared assembly 按独立 Decision 配置决定启用接点；任一开启就准备一个 evaluator，全关闭不读 key。
`tools.discovery` 向 `ToolSearchTool` 注入，`memory.recall` 仅向 `MemorySearchTool` 注入，不改变
共享 MemoryService。Hook 工厂先完成，客户端首次 evaluate 才创建 HTTP 资源。
`RuntimeEnvironment.decision_client` 是业务借用对象，`owned_decision_client` 仅记录自建对象；
环境关闭时在 MCP/command 清理之后关闭自建客户端，即使前面的关闭失败也执行。child 各自
构造、关闭自己的客户端，借用 SDK 对象不关闭。见 [Decision](../decision/README.md)。

`iris.runtime` 是 Agent lifecycle 的低层 inner engine。它从一个已持久化的
`RuntimeCursor` 开始，通过调用方提供的 `RuntimeCommitPort` 推进 provider 与工具循环，直到
completed、waiting、budget、cancel、deadline、failed 或 outcome unknown。它不创建 logical
run、不选择 store，也不拥有 cancellation/recovery 的公开编排。

完整运行请使用 `iris.harness.AgentRunner`。只有实现自定义 lifecycle owner 时才直接调用
`AgentRuntime.execute()`。

`RuntimeEnvironment.hook_dispatcher` 保存当前 Agent 的可选进程内派发依赖，不保存到 checkpoint。
环境构造时把同一 dispatcher 和 command binding 交给工具执行器。`RuntimeFactory.from_config()`
与 `from_config_path()` 均接收 `hooks: Sequence[HookRegistration] = ()` 和
`tool_middlewares: Sequence[ToolMiddleware] = ()`，同 Runner 入口共用唯一内部装配。
YAML 的 `hooks` / `middleware.tools` 在前，SDK 项追加在后；每项工厂每次装配只构造一次，
随后跨本 Agent 的 session/Run 复用实例。child 只装配自己的配置，不继承父 SDK 项。

扩展工厂使用 `factory(**options)` 同步构造 async handler 或 `ToolMiddleware`，在 provider、
memory、MCP 资源构造前执行；导入和构造失败为 `IrisConfigError`。命令服务此时只是惰性 binding，
真正的 MCP/命令 prepare 与失败清理仍归现有环境 owner。没有任何 Hook 时不创建 dispatcher。
YAML、Python SDK 和命令 JSON 协议示例见 [Hooks](../hooks/README.md)。

Factory 可保存 `run.started` / `run.finished` 处理器供 `AgentRunner(runtime=..., store=...)`
使用；直接 `AgentRuntime.execute()` 只派发工具事件，不产生 logical-run 事件。

普通工具在权限刷新与 durable claim 后执行 `tool.before`，实际 body 已知后才执行符合资格的
`tool.after`。反馈通过原 `ToolResult`、历史消息和 cursor 提交；恢复已有结果不会重发处理器。
`HOOK_REJECTED` / `HOOK_ERROR` 保持工具错误，但不触发 `ToolErrorPolicy.STOP`，因此仍可接收
批末 steer，并向下一获准模型步骤反馈原因。其他错误、取消、期限和资源清理规则保持不变。
after 控制使用调用级槽，串行与并发都先提交允许提交的已知前缀；未知附加动作由工具层收口，
已收口时不把确定的 body 改为 unknown。父侧 subagent 专用路径继续绕过工具 Hooks。
同一事件的处理器串行执行，不代表不同工具调用全局串行。工具 Middleware 的单次
`wrap_tool_call(call, call_next)` 契约见 [工具扩展](../tools/README.md)。

runtime 始终使用同一逻辑请求、工具定义与流式事件契约；provider 构造时默认选择 Responses，
也可显式选择 Chat Completions。工具定义、强制选择和请求计量的协议投影由 adapter 负责。
只有完整成功响应可以提交 assistant 或执行工具；失败、未完成和终态前断流走失败结算。
runtime 只携带本次未结算的主模型用量，
由 harness 的既有 FinishRun 路径原子累加；摘要用量仍独立归入 compaction，不重复记账。

MCPTool 经普通工具链进入串行执行。公共 `IrisToolOutcomeUnknownError` 使用已有
`_unknown_tool_outcome` 结算未确定的 claim，不新增 stop reason 或持久化协议；受信只读的
SDK 错误仍是普通 ToolResult，遵守 ToolErrorPolicy。MCP 不另建取消 watcher。

shared assembly 同步读取 `AgentConfig.mcp` 声明，将 `MCPManager` 绑定到原 registry，构造时
不连接。`RuntimeEnvironment.aprepare()` 准备命令服务与该 manager；`aclose()` 关闭独立 MCP
资源，root 环境还关闭其命令服务，child 只借用共享服务。低层调用者必须
在 execute 前准备并在所有执行结束后关闭。环境不关闭外部注入的 provider、memory 或 store。
root runner 自动管理准备时机，多 run 复用同一固定目录与连接；child 由 harness 在 admission
前准备，并在 WAITING/结束后关闭独立资源，恢复时重建。

`exec.command` 与 `exec.python` 借用同一个 root 命令服务；只注册 `exec.python` 的 root/child
同样获得 command_environment 与对应 system 环境提示。Native 有效 writes=deny 时，两个入口
都会在装配时被拒绝。Python 异常作为普通工具结果回到现有模型循环，不新增 Python 专属恢复路径。
Docker 命令服务内部拥有 [`DockerSandbox`](../sandbox/README.md) 资源对象；runtime 仍只管理
原 `CommandBinding`，不增加独立的 sandbox 准备或关闭路径。

装配先解析 provider，再由 memory 配置工厂统一处理 `memory.enabled`。关闭时不接入服务，
即使传入 `memory_service` 也不挂载；开启时优先复用注入对象，否则将同一 provider、
`model.name`、`memory.overview` 与 `memory.generation` 配置绑定到新建的 SQLite service。
有效服务自动提供 Search/Fetch，写工具仍显式配置。构造过程不调用模型；宿主可以显式调用
`refresh_overview()`；开启自动 generation 的 root runner 须显式绑定宿主维护协调器，由它统一安排空闲生成。注入服务保留自己的
生成依赖。开关在构建时确定，改配置后重建 Agent 并使用新会话。

`RuntimeEnvironment.execution_scope` 明确保留 ROOT/CHILD，child 不注册自动维护。
多个 root runner 共享宿主创建的 `MaintenanceCoordinator`；runtime 不创建或持有调度器。
Runtime 只在 `_compact_request()` 已经选出实际压缩范围后，通过可选
`RuntimeCapturePort.request_capture(run_id, through_count)` 通知已提交原文范围。
普通请求与没有可压缩前缀的早退不会提示；该同步端口不等待 IO 或记忆模型，不改变
`RuntimeCommitPort` 的持久运行事实职责。后台 capture/flush/dream 和关闭均由 harness 管理，
当前压缩无需等待新记忆，成功后仍只采用当时已经发布的概览。

Runner 把 lifecycle `source_id` 交给 ToolBridge，后者只将该值放入已有工具 metadata，
不查询 lifecycle。Memory 写工具以来源、Run 与 call ID 的组合标识事件，避免不同会话
或独立 lifecycle store 的同名调用被误关联；未绑定来源的低层调用不自动冒充已捕获 Run。

## 依赖方向

```text
AgentRunner -> AgentRuntime.execute -> RuntimeCommitPort
     |                                  |
     +------------ LifecycleStore <-----+
```

- `RuntimeFactory` 装配 context、provider、tools、workspace，以及可选 memory service 和宿主 context source；
- `RuntimeEnvironment` 只保存 engine live dependencies，没有 session/lifecycle store 或
  interaction service；
- runtime 不 import harness，也不直接写 SQLite；
- exact session、checkpoint、tool claim/result 与 interaction 写入由 commit port 提供。
- commit、reservation 与 claim DTO 使用不可变 dataclass，仅传递进程内已验证事实；
  包装提交事实不会再次扫描 cursor。持久化 cursor 的完整解析仍由 load/recovery 边界负责。
- 可选的 `RuntimeSteeringPort` 只向当前 activation 的安全边界提供瞬时输入，不拥有 queue 或
  persistence。

## 低层调用契约

```python
result = await runtime.execute(
    activation,
    commits=commit_port,
    cancellation=cancellation_signal,
    steering=steering_port,  # 可选；省略时保持原行为
    stream_sink=stream_sink,  # 可选；启用同进程 live event
)
```

`RuntimeActivationInput` 包含 run/activation/session identity、`start | resume | recover` kind、
固定的 `RuntimeExecutionOptions` 和 JSON-safe cursor。`RuntimeActivationResult` 只返回 engine
事实；调用方必须从 durable store 重载最终 `RunResult`。

所有 activation 都携带原始 `run_input` 与创建 run 时的 `initial_session_message_count`。
`run_input` 为 `str | list[DataBlock]`；输入归档保持图片与文字顺序，不重新处理图片。
engine 在 `before_input` 准备首次窗口、BCI 和用户输入，通过 `commit_run_input()`
原子保存窗口与输入后进入 `before_model`，不消耗模型 reservation 或增加 step index。
BCI 只在输入阶段构建；后续步骤及已提交输入的 resume/recover 使用历史，不重复追加或渲染。
checkpoint 使用版本 4，cursor 必须提供 `visible_tool_names` 和 `todo_reminder_step`；旧版在恢复边界拒绝，不推断
旧 cursor 的输入状态或当时可见工具集合。

`RuntimeCommitPort.record_compaction_usage(TokenUsage)` 独立保存每份摘要响应用量；
`commit_compaction(RuntimeCompactionCommit)` 按选择区间时的 session revision 原子替换摘要投影与窗口。
后者推进 session/checkpoint revision，保持原文、执行 cursor 和 pending 主模型 reservation。
每次 `before_model` 检查完整输入，实际 LLM 摘要在主步骤 reservation 获准后进行，不额外消耗主步骤预算。

### 宿主动态上下文与选材

启用 `todo.enabled` 后，同一采集段还会读取当前会话 Markdown，并合并 required 的
`iris.todo` 贡献；无需注入 source。一步只读一次，压缩和摘要重试复用这份快照，下一步才
刷新文件。格式诊断交给模型修复，读取或模板失败保留 `TODO_ERROR`。外部 source 不得占用
保留 key `iris.todo`。完整格式和普通文件工具规则见 [Todo 说明](../todo/README.md)。

`RuntimeFactory.from_config()` 与 `from_config_path()` 接收可选 `context_source=`，协议与示例见
[`iris.context`](../context/README.md#宿主动态快照)。source 存在时，每次 `before_model` 在
model-step reservation 获准并检查取消和 deadline 后采集一次；未获准的步骤不采集。scope
提供 session/run 身份、step index、workspace 和原始输入的纯文字 `run_input`；纯图片时为空字符串。
下一步骤及恢复到 `before_model` 时重新采集，child 不继承 parent source。

采集受当前 run 剩余 deadline 限制，额度到期返回 `DEADLINE_EXCEEDED`；source 自身的普通
异常（包括自行抛出的 `TimeoutError`）以 `IrisContextError` 结束本次 activation，不沿用旧值。
协作式取消与 task cancellation 沿既有控制路径结算。`context_policy.enabled=false` 时注入
source 会在装配时报 `IrisConfigError`。

完整快照渲染为 history 后的一条 `runtime_snapshot` user 消息。未注入 source 且 Todo 关闭时不加消息；
空快照明确表示当前无已提供状态。它不改写稳定 system、原始任务、已归档 BCI 或 durable
history，也不进入摘要原料。需要后续精确回读的内容应先由宿主通过工具结果或文件保存。

低于压力线时保留全部贡献。达到压力线后，先移除宿主显式标为 `required=False` 的尾部贡献，
再批量折叠重复并短化旧工具正文，最后按需要撤下可选 deferred 工具定义；仍不足时
进入原有 LLM compaction。
required 条目保持，priority 较低者先移除，相同 priority 时后返回者先移除。每次变动重算
完整请求，包含静态上下文、历史、动态消息、模型选项与工具定义。模型不能按正文语义
自行决定删除哪些宿主约束。

可选条目只在本步骤初次请求选材一次；候选摘要切点、摘要重试和成功压缩后的最终请求共用
已选集合，不因腾出空间重新补入。下一步骤重新采集后可重新选择。即使 `include_tools=false`
或 effective `tool_choice` 不允许回读，动态快照、optional 选材和 LLM compaction 仍然工作；
工具正文裁剪则遵循下节的回读条件。

### 按需工具定义

`context_policy.deferred_tools` 默认关闭。开启后 shared assembly 自动注册 `tool_search`，
将 MCP 目录标记 deferred；Python 工具保留作者的声明。MCP 仍完整 prepare，原有 eager
工具、`context_read/search` 与 `load_skill` 不因此隐藏。搜索继续使用本地 BM25-like 排名，
参数与结果见 [tools 说明](../tools/README.md#deferred-discovery--tool_search)。

store 随消息提交增量维护 session 的发现、成功使用、最新搜索和首项保护投影；
[`_tool_context.py`](./_tool_context.py) 直接消费该投影，不在每一步重扫原文。
事实来自已提交结果中的 `metadata.extra.context_revealed_tools`，不解析搜索正文或摘要。只有成功且已提交的
搜索结果产生披露；同批次的后续工具调用也不能使用刚搜到的名称。下一次 `before_model`
才选择其逻辑工具定义及完整参数 JSON Schema，不截断参数定义。候选必须仍存在于当前 registry 且符合静态 base
view；deny 优先，只有宿主原始 allow 可越过组过滤，搜索不会改变共享 `allow`。

eager 工具和 host base allow 为必需集合。模型配置与 request_options 合并后的 effective
`tool_choice` 若强制某个工具，该工具也必需，即使原本 deferred 或尚未搜索。别名解析为
canonical name；目标不存在或被 base view 排除时报告 `IrisConfigError`，不发送缺少目标
工具定义的强制请求。`include_tools=false` 或 effective `tool_choice="none"` 不发送工具定义。

可选候选按最新一次搜索排名优先，再按最近成功使用、最近发现和 canonical name 排序。
当前搜索批次之后尚无已提交 assistant 主响应时，保护该批次每次成功搜索的首项，保证
“搜索后使用”的机会；后继主响应包括最终文字答复都会消费保护，未提交响应和 summary 不会。
其余候选在宿主 optional 贡献之后按逆序撤下，每次重算完整请求。必需项和受保护首项仍然
过大时进入既有压缩/容量错误路径，不撤下它们以回避预算。

优先级决定成员，最终工具定义保持 registry 顺序。首次选材后的工具集合在本步骤的
预算规划、摘要重试与压缩后请求中保持；移除工具定义不删除历史发现事实，下一步骤可重选，
再次搜索也可提升其顺序。回读型正文裁剪仍只在最终请求可调用 `context_read` 时执行。

最终请求的 canonical names 作为 immutable `RuntimeCursor.visible_tool_names` 与 assistant
调用同事务保存。新响应 preflight、批次继续、HITL 和恢复使用同一集合，并保留当前 base
目录过滤与执行前 permission refresh。未披露名称返回 `TOOL_NOT_ALLOWED`；其它 session 的
搜索不能改变正在等待的批次。部分推进保留集合，离开 `tool_batch` 时清空；恢复批次不重新
采集 source 或运行选材。Fork 只继承复制历史前缀中的发现，child 使用自己的配置、历史和搜索。

### 历史投影与摘要构造

输入准备先读 `load_session_header()`；已有窗口或没有 memory service 时不读历史。
主步骤通过 `load_model_context(include_tool_discovery=...)` 一次读取同一快照中的摘要、
未覆盖后缀，以及摘要边界前受保护的本 run 原始输入、最新已归档 steer 与 BCI。
禁用本步按需工具披露时不读取发现 JSON；消息提交仍正常维护投影。
内部 `compaction.py` 消费这个有效范围，新增摘要边界推进后重新定位保护锚点。
历史投影依次放入摘要消息、已覆盖锚点、未覆盖原文；assembler 将固定 system、静态 memory
放在历史之前。BCI 用 `context_kind=before_current_input` 标记；Search/Fetch 结果属于普通工具
历史，不加入强制保护集合。摘要只在投影时包装一层 `<summary>`，不追加回原文。
切点保持 assistant 的整批 tool calls/results 完整，近期原文是软目标，大组放不下时可以仅留
较小的最近组，或将 suffix 留空。当前 run 已完成的工具步骤也可压缩。

图片跟随所属消息保留，不因模型看过一次而移出。当前 run 的初始输入、最新 steer 与保留尾部
继续携带原 `ImageBlock`；已覆盖锚点只恢复一次。工具整组与 assistant 的 typed 正文及附着
metadata 一起保留或退出，runtime 不解释协议重放字段。剩余图片使请求仍超预算时，沿既有
压缩失败路径保留原文和上次覆盖边界，不通过去图或降质满足容量。

默认启用的 `context_policy` 在投影前给已外置工具结果附加 `result:<message_index>:<block_index>`
回读引用，后缀按摘要覆盖数偏移，前缀锚点保留原始下标，summary 插入后不会重新编号。该视图使用 copy-on-write，不把
取回提示写回 durable message；提示作为独立 `TextBlock` 追加，原有数据块顺序保持不变。
引用和 `context_read/search` 工具定义一并进入完整请求计量。

[`_context_projection.py`](./_context_projection.py) 的 `project_context_request()` 先重放窗口已采用
的正文；完整请求达到 80% trigger 后，先移除尾部可选动态贡献，再折叠重复并短化旧 observation，
尽力降到 60% 目标。候选耗尽但已低于 trigger 也可采用。仍有压力才撤下可选 deferred 定义；
仍未解除则丢弃新正文候选，将已选工具和旧固定视图交给摘要。每项正文替换都须让完整请求估算
实际下降；单次大结果仍由 artifact 处理。

- 资格来自执行时保存的 `metadata.extra.context_retention="observation"`，不是当前工具目录。
  错误、未闭合调用、keep 结果、用户和 assistant 文字、summary 与任务锚点不被短化。
- 默认保留最近两个已闭合工具批次；一批是 assistant 的完整 calls 与对应 results，普通消息
  不算工具批次。该保护只用于确定性裁剪，不增加 LLM 摘要的硬保留条件。
- 精确判等使用已保存的规范工具名、key 排序后的 JSON 参数及完整内联文字投影。保留最新代表和
  近期保护组；较早副本只引用本次结果自己的原文 ref。不同结果、artifact 预览或文件路径
  不作为相等证据，也不为判等读取大文件。每次工具调用照常执行，所有 call/result 均保留。
  含 `ImageBlock` 的结果不参与文字判重，即使文字或图片路径相同。
- 旧结果预览默认 512 字符，分配给正文 head 384 / tail 128；说明和稳定 ref 额外计入请求。
  已 offload 的长预览也可短化，但实际保留的去重代表不会再被短化。短化只合并替换文字，
  图片及其相对顺序保持，候选完整请求的重新计量仍包含视觉成本。

新增正文裁剪要求最终工具集合中可见 `context_read`，且模型配置与本次 request_options 合并后的
effective `tool_choice` 允许调用它。`include_tools=false`、`tool_choice="none"`、隐藏回读
工具或强制另一具体工具时不新增裁剪；强制 `context_read` 本身仍可裁剪。已有投影始终重放，
context policy 开关与预览配置仅控制新批次。原有 LLM compaction 不因此关闭。

规划返回 `ContextProjectionResult(measured, snapshot, additions)`。主请求发送前通过
`commit_context_projection(RuntimeContextProjectionCommit)` 将新增记录存入窗口，并同步
session revision 与 checkpoint，保持 cursor/reservation/usage。相同结果不再次改写；重启和
后续 Run 重放固定文字，fork 创建自己的新窗口。摘要切点候选只调用 `replay_context_request()`，
不规划新裁剪；摘要成功删除已覆盖记录并保留尾部记录。摘要原料仍是未裁剪的已归档原文，
大结果只保留已有预览与 ref，不自动扫描全部 artifact。

新摘要原料只取本次后缀中新增覆盖的原文；Capture 使用完整消息总数，而非后缀长度。
公开完整历史和回读接口保持原义。无摘要时后缀仍是完整历史；Fork 仍一次复制并返回完整
截止前缀，再从该前缀初始化发现投影，不继承 parent 截点后的发现或执行 checkpoint。

`_compaction_summary.py` 先在摘要副本中将顶层与工具结果内的图片替换为引用文字，包含名称、
original/model 的路径、MIME、尺寸及所属 message/result 位置；原始图片块不被修改。
随后把全部文本块、调用参数、工具结果文字及必要 error/artifact 引用按顺序
序列化；大块按字符覆盖范围分片，调用是否完成与结果文字是否读完分别标识。每一批都用
当前工作摘要重新计算完整输入，不丢弃尚未处理的片段。
摘要请求只有文字，不读取图片文件、不携带 data URL、base64 或原消息的协议 replay metadata。
图片标记只证明图片存在且可以定位；摘要保留已经表达的视觉结论，不补写未描述的图片细节，
因此摘要模型无需具备视觉能力。
记录 header 包含原始 `message:<index>` / `result:<message_index>:<block_index>`，摘要指令要求
保留后续仍需使用的精确引用；回读通过 harness 提供的 context access port 访问保存材料，
不让 runtime 直接读取生命周期数据库或重新执行历史工具。
完整记录前缀采用指数探测与二分细化，只有下一条正文需要时才做字符切分，避免逐条重算
全部已接受前缀。每个返回批次都经过完整请求计量；分批不承诺最大装填率，也不跨批缓存工作摘要。
切点规划复用相同空后缀的估算，不改变完整消息组和近期原文保留规则。

摘要指令使用项目 `compaction.j2`，种子要求七栏 Markdown、正文跟随对话主要语言。
手工编辑项目模板可替换指令与输出格式；模板目录由 `prompts.root` 配置。
旧摘要与本批历史仍由框架提供，user 消息包装使用同目录的 `compaction_input.j2`。
每次完整压缩开始从 `RuntimeEnvironment.prompt_source` 取得新快照；两个入口及其动态
include/import/extends 依赖在内存中固定，全部批次、预算计量及重试共用，下一次压缩才采用修改。
摘要指令仍去除首尾空白；没有标题 parser 或格式修复循环。来源配置见 [prompts](../prompts/README.md)。

快照使用共享 `iris.utils.TemplateRenderer` 的内存源能力，默认关闭自动转义；
摘要输入中的 JSON、引号和 `<>&` 按原文保留。模板读取或渲染失败在 runtime 边界转换为
`IrisContextError`，继续使用 `context` 错误来源。

摘要请求复用有效主模型选项，覆盖为非流式、无工具/response schema、输出上限 S，并设置
`num_retries=0`。候选只存在于内存，全部分块完成后才由外层提交。摘要消费只接受完整非空
文本；`IrisContextCompactionError` 使用 `context` 来源及 `CONTEXT_COMPACTION_*` 错误码。

确定性选材与正文减载后，完整输入仍达到可用预算 B 的 80% 时选择新增摘要前缀；没有新增前缀且
输入不超过 B 时直接继续。
有新增前缀时，先保存每份返回响应的 `RunUsage.compaction`，再检查摘要是否完整有效。
全部分块完成后，完整主请求须不超过 80% 且比压缩前更小，才能原子提交投影。摘要不进入主
response 的 message delta，也不增加主步骤 reservation。

整次操作共用默认 300 秒额度，分块与重试不重置时钟；每次请求同时受剩余 run deadline 和
更短的 request timeout 限制。只对当前失败分块的连接、超时或限流错误重试一次。压缩后重新
读取 run 剩余时间，不延长原始 deadline。取消沿用原语义，排队 steer 留到既有主响应/工具边界。

压缩一旦开始，失败就结束当前 run；保留原文、上次已提交摘要与窗口和已经记录的摘要用量。
摘要投影已提交但主响应尚未提交时，恢复使用新摘要、已提交窗口与同一个 pending reservation；WAITING
先继续原工具流程，`outcome_ready` 只结算。主 provider 实际超窗不会触发额外压缩重试。

cursor 位置只有：

- `before_input`：准备并原子归档本轮输入，完成后进入 `before_model`；
- `before_model`：可预留下一次 provider step；
- `tool_batch`：provider response 已提交，按 `next_tool_index` 推进 exact tool calls；
- `outcome_ready`：assistant outcome 已提交，只差 lifecycle terminal settlement。

无工具的 provider response 先处理真实 steer，再按当步清单和剩余预算决定是否安排唯一的
Todo 自查。安排时只提交 assistant，cursor 进入下一步 `before_model` 并记录必需字段
`todo_reminder_step`；否则以 `CheckpointResumability.OUTCOME_READY` 提交。
目标步骤将自查指令合入 required Todo 贡献，之后的 cursor 转换保留编号。checkpoint v4
要求显式提供该字段，新 Run 为 None；旧 payload 不自动补值。
`ModelStepReservation.remaining_model_steps` 来自已接受的 Run usage，表示当前获准步骤之外
还能预留几步，复用已预付的最后一步时为 0；它不替代下一步正式 reserve。工具 effect 前
必须 durable claim，result 后必须 durable commit；claim 后无法证明结果时返回
`TOOL_OUTCOME_UNKNOWN`，不得重放 effect。

模型返回工具批次后，runtime 先提交 assistant、整批 prepared facts 与初始 tool cursor，
再按原始顺序推进。普通调用的结果提交后，才在当前 `next_tool_index` 对应的人工 gate
原子提交 waiting checkpoint 与 interaction；恢复不会重复已经提交的前缀调用。
人工响应绑定该 durable subject。等待期间动态权限变为 ALLOW 时，批准可继续执行；变为
DENY 时，批准仍返回权限拒绝结果。用户主动拒绝保持 `USER_REJECTED`，执行前仍刷新权限。
生成 tool fact 时直接复用已有人工请求的调用指纹；没有人工请求时才按精确参数和 workspace 计算。

工具路径通过 `ToolBridge.preflight()` 形成计划，再调用带执行守卫的 `execute_prepared()`；
工具结果统一经 `ToolResult.to_msg()` 投影为 history 消息。
普通工具与 child 续接复用 executor 的最终结果处理，统一保留完整输出引用并裁剪模型正文。

## 上下文准备诊断

每次获准的 `before_model` 准备使用一个 `ContextPreparation`，关联配置快照、session/run/
activation、步骤与独立 `preparation_id`。退出准备区间时，经已有 stream sink 发布一次只读结果：
正常为 `ready`，错误为 `failed`，取消或期限终止为 `cancelled`。

`ContextStage` 记录装配、去重、可选材料与工具选择、旧结果预览、摘要和最终请求的实际计量；
`ContextDecision` 解释保留、替换、移除或摘要的来源及原因。阶段区分 `applied`、`skipped`、
`candidate` 和 `rejected`，压缩规划中的候选不表示已经提交。最终快照保存选中的工具、动态
contribution keys、保护引用与输入 token 估算，不为诊断额外调用 estimator 或模型。

这些事实不进入 checkpoint，不裁决执行或恢复。`RuntimeEventSink.emit()` 的当前参数是
`RuntimeStreamEvent | ContextPreparation`；自定义 sink 需要处理两种类型。诊断发布失败只记日志，
不改变业务结果。测试见 `tests/runtime/test_context_diagnostics.py`。

## 可选 live streaming

`iris.providers.CompletionProvider` 必须同时实现 `complete()` 和同步
`estimate_input_tokens(request)`；后者
计量应用模型选项及工具定义后的完整请求。自定义 provider 与测试替身直接满足同一契约。
`RuntimeEnvironment.agent_config.compaction` 携带压缩配置，无需独立环境字段。
摘要始终直接使用 `complete()`，不会向 host 发布摘要正文或摘要模型 stream 事件。

真实处理新前缀时发布 `context.compaction.started`；投影提交成功后发布
`context.compaction.completed`，然后才发布主 `model.step.started`。未完成则发布
`context.compaction.failed`，具体错误仍由最终 run 结果解释。三种状态复用现有 identity，
没有独立 payload 模型；durable `context.compacted` 保留在事件历史中。

`stream_sink=None` 精确保留 complete-only 路径：runtime 继续调用
`CompletionProvider.complete()`，请求的 `stream` 强制为 `False`，不受 `request_options` 覆盖。
传入同步 `RuntimeEventSink` 时，
runtime 通过 `iris.providers.StreamingProvider` structural capability 检测 `stream()`；capability
缺失会以 `PROVIDER_STREAM_ERROR/provider` 失败，不回退到 `complete()`，也不伪造 token。

streaming 路径只复制当前可信请求并把 `stream` 设为 `True`，然后在 provider async iterator 上
direct-pull。Runtime 先发布 `model.step.started`，再把每条 `ModelStreamEvent` 包装为
`model.event` 同步交给 sink。partial、usage 和 provider terminal 都只是 live facts；只有
`response.completed` 携带的完整 `LLMResponse` 会进入既有 `to_msg()`、steering、tool preflight
与 `RuntimeModelStepCommit` 路径。failed/cancelled terminal 或合法终态前 EOF 不提交 assistant、
history、checkpoint 或工具调用。Runtime 在 terminal、EOF、失败或取消退出时显式关闭 typed
provider iterator；清理失败只记录 warning。Provider completed 也不代表 durable commit 已成功。

工具 live event 保持既有 effect gate：完整 `ToolUseBlock` 才发布 `tool.preparing` 并进入
preflight；`tool.started` 只在 permission refresh、activation fence 与 durable claim 成功后、
middleware/body 前发布；`tool.completed` 只在 ordered `commit_tool_result()` 成功后携带完整
`ToolResult` 发布。并发工具 body 可以乱序结束，但 completed event 仍按 model ordinal。
普通 `RuntimeStreamEvent` 发布不 await sink、不创建 queue，也不捕获自定义 sink 的异常；
publisher 隔离由 harness-owned sink 负责。上下文诊断使用前述独立的 best-effort 发布边界。

## Runtime steering

自定义 lifecycle owner 可以为一次 `execute()` 调用传入 activation-scoped
`RuntimeSteeringPort`。`claim(run_id, activation_id)` 每个安全边界最多返回一条
`SteeringInput`；该 frozen model 只包含非空 `submission_id` 与 `Role.USER` message。Runtime
不创建 queue，也不把 claim 状态写入 cursor、checkpoint 或 store。

Runtime 只在两个位置 claim：

- 无工具 assistant response 已生成、`commit_model_step` 之前；成功时将 assistant 与 steer
  user message 放入同一 delta，cursor 进入下一 `before_model`，resumability 为 `SAFE`；
- 同批次 final ordered tool result 已知、最终 `commit_tool_result` 之前；成功时将 tool result
  与 steer user message 放入同一 delta，沿用下一 `before_model` cursor。

中间工具结果、provider/tool effect 执行中、HITL waiting、`outcome_ready`、cancellation、deadline
和 STOP terminal error 都不会 claim。Claim 返回后到同步 commit 与 `acknowledge()` / `fail()`
之间没有 `await`：commit 成功才 acknowledge，commit 异常则 fail `commit_failed` 并原样传播；
callback 自身的异常只记录日志，不会覆盖 durable 结果。传入 `None` 或 claim 返回 `None` 时，
既有 cursor、message delta、resumability 与 outcome 语义不变。

## 有界工具并发

在 `RETURN_TO_MODEL` 策略下，runtime 会把连续的“只读且声明为并发安全”调用组成内部窗口，
每个窗口最多 8 条。8 是私有实现上限，不是 YAML、`RuntimeExecutionOptions` 或环境变量配置。

窗口只覆盖连续候选。STOP、HITL、preflight result、WRITE/EXECUTE/NETWORK/MCP/AGENT，以及任一
不安全或分类失败的调用都是串行屏障，后序调用不能跨过屏障启动。整个 batch 复用首次生成的
typed tool plan；每个 child 在 body 前只刷新 permission 并提交 exact durable claim，不重复
schema validation。body 可以乱序结束，但 result message、cursor、
session history、checkpoint 和 committed event 只按原始 ordinal 的连续前缀推进。多个
`TOOL_CALL_CLAIMED` telemetry event 的先后顺序不是契约。

control interruption 只提交首个未知 body 空洞之前的已知 `ToolResult`；后序内存结果不会跳洞。
每个调用有独立的控制槽，包装器在 body 已知后的取消先保留结果，由 Runtime 提交后再兑现。
并发窗口也会因正常返回但携带控制/清理错误而停止并排空 siblings；首个完成批次的最小 ordinal
决定停止原因，窗口自己取消 sibling 不会改成 SDK 取消。有待处理控制时不接收批末 steer。
任何未提交的 durable claim 都会让取消、deadline 或程序中断最终 fail closed 为
`OUTCOME_UNKNOWN`，包括只读调用。父 task 或基础设施退出前，runtime 会 cancel 并 drain
自己创建的 children。
协作式取消使用 `iris.exceptions.IrisCancellationRequestedError`；runtime 将它转换为 activation
outcome，而不是普通工具错误。

普通 async callable、自定义异步 `BaseTool` 和 THREAD callable 共用 `ToolExecutor` 的 body
取消桥：signal 触发 body task 取消并等待其清理，已完成或响应取消后正常返回的结果仍进入既有
后处理和提交路径。外层取消、timeout 或 sibling cancellation 到达时也先 drain，按 ordinal
提交已收回的确定结果；随后传播外层取消或结算期限，不把延后返回误判为正常成功。
`asyncio.timeout().expired()` 保留单次 timeout 事实；无确定结果时仍沿用 unknown 语义。
`wrap_tool_call` 的后置部分被取消时，已知下游结果仍完成必要最终化并提交；
压住 `CancelledError` 的协程及 INLINE 阻塞仍可能延迟退出。

并发文件读取共享同一个 `ReadFileState` identity；worker 只返回不可变 observation，由 event
loop 合并。窗口 settle 后的 checkpoint snapshot 包含合并记录，后续串行 write barrier 可以
继续执行 stale-read 检查。checkpoint 中的 raw dict 只在 `ToolBridge.restore_read_state()`
恢复边界解析一次；runtime 内部始终传递 typed state，snapshot 直接序列化该对象。
内置 write/edit 使用独立记录快照在线程完成本地操作，再由 loop 合并该文件观测；artifact
归一化与落盘同样在线程执行。这些有限本地 IO 会收回实际结果后再结束等待，不强停线程。
同步 callable 默认 inline；显式 `CallableExecutionMode.THREAD` 才把
阻塞 body 放入 worker。线程无法安全强停，取消或 timeout 只停止 async waiter；claim 未结算时
runtime 以 `OUTCOME_UNKNOWN` 收口，晚到结果不能推进 history、cursor、checkpoint 或 events。
thread placement 不承诺 CPU 加速。NETWORK/MCP 和写入调用串行执行，不属于此并发窗口；
窗口只调度满足上述分类条件的只读调用，并沿用逐调用的 durable claim 与有序提交契约。

## 命令期限与停止事实

命令工具声明 `ToolTimeoutOwner.TOOL`，自行持有单命令期限和进程收尾。Runtime 传入原始
tool timeout，不再套普通工具超时；run 总期限仍由外层 owner 管理。当前调用的停止收据与
清理错误保存在共享 `CommandStopSlot`，终止/unknown 出口通过进程内字段交给 harness。
已知结果先提交，`RuntimeActivationResult.cleanup_error` 与原取消、期限或失败 outcome 一起交接，
让 harness 保留该结算意图；原始 SDK task 取消仍重抛，未消费的命令槽供 harness 收尾。
模型接受结果继续运行时释放该槽，控制与收据不进入历史或 checkpoint。

## Memory 概览窗口与自主读取

有效 memory service 存在且 session 的 `context_window` 尚为 `None` 时，Runtime 按 `read_namespaces` 的配置顺序
调用一次 `MemoryService.aload_overviews()`。用包含本次 BCI/user 的完整待发送请求选择窗口，
将概览、输入与 checkpoint 同次提交，再向 provider 发送。显式空窗口表示已经初始化。
Service 存在时，普通新 run、工具循环、steer、HITL 与输入提交后的 recovery 复用已提交文本；只有新 session
或成功压缩才采用新版概览。Fork 的目标窗口为 `None`，首输入重新采用。

统一请求构造入口通过 `system_addendum` 追加一次运行环境段，再追加已采用的 memory 概览。
环境段始终提供 host OS；显式注册命令工具时另提供实际 command mode、command OS 与 shell，
指导模型选择命令语法。两段都计入最终 system 的长度限制，不写入 BCI 或历史。
`RuntimeEnvironment.memory_service is None` 时只省略概览，即使 session 保存着旧概览也不追加。
普通请求与恢复不因此读取或改写窗口，也不额外
推进 session revision；静态 memory、BCI 和包含既有工具结果的普通历史继续保留。成功压缩沿
原事务一起提交新摘要、清空概览并保留未覆盖后缀的正文投影；失败保留旧摘要和窗口，
后续无 Service 请求仍屏蔽该概览。

`full` 包含核心事实与知识范围，`navigation` 仅包含知识范围。全部 namespace、状态警告、
实际工具指引和包装共享 `floor(compaction.input_budget_tokens * memory.overview.system_budget_ratio)`
额度，默认比例为 2%。Provider 对同一完整请求有无概览的估算差额就是开销；原有 system、
静态 memory、历史和工具定义不重复计费。Full 超专用额度或可降级的 system/请求容量时，
整体尝试 navigation；知识范围仍超额则报告容量错误，不截断 namespace 或增加第三种降级。
普通历史的整体容量继续由原有压缩流程处理。
full/base 的专用额度差额使用同形、未裁剪的历史计算；压缩后采用新窗口时，两者也携带同一份
已选动态快照与工具定义，避免把历史正文释放量计入概览成本。选定窗口后，实际主请求再经过
上述投影；成功压缩采用的新窗口也走同一路径，不重新选择动态贡献或工具集合。

内部 `MeasuredRequest` 将精确请求与其完整输入 token 数一起传递。动态快照在请求装配时
追加一次后计量；正文、工具定义或概览发生变化时才计量新候选。未改变请求的投影、压缩入口
和切点选择直接复用已有数字，低压力主步骤只计量一次。窗口采用返回选中的未裁剪请求及计量，
后续投影直接消费它，不重建或重复估算；navigation 的完整请求仍超限时继续交给压缩处理。
这是单个候选的结果传递，不建立跨请求缓存，也不把各工具的独立 token 数相加来代替整包估算。

概览指引、标题和正文包装由 [`memory_context.j2`](../prompts/memory_context.j2) 管理，
通过 `RuntimeEnvironment.prompt_snapshot` 渲染构造期正文。Python 提供当前概览与实际可用工具数据，
窗口预算仍以实际渲染后准备发送的请求计算。

概览通过 `ContextBuilder.build(system_addendum=...)` 放在 system 模板结果之后，计入 system
字符上限，不写入消息历史。`context.yaml` 中的静态 memory slot 保持原位置。成功压缩把新摘要、
实际新窗口、checkpoint 和事件一起提交，随后的主请求立即使用该窗口；失败或取消保留旧窗口。

模型指引将概览作为导航；问题涉及历史时，缺概览或主题未被提及仍可按问题查询。
Search/Fetch 读取当前最新条目，不受概览主题范围限制。工具说明仅列实际启用的
`memory_search`/`memory_fetch`，尊重 `include_tools`；仅 Fetch 时按已知 ID 读取。窗口中的
说明保持稳定，执行时仍使用当前工具注册表和权限。Search/Fetch 结果沿普通工具历史与压缩处理。

窗口指引要求模型按正文核对事实的适用对象和条件：提及某个对象不代表事实属于它；片段足够
时停止，仅为缺失的必要信息补查。Search 的参数语义由工具说明提供，支持普通 query 的 OR
匹配与可选 `required_terms` 必要词组；`has_more` 不要求取全候选。Fetch 用于缺少的正文或
来源元数据，也可重新核对已知 ID 的当前值；没有新增自动查询或固定搜索次数限制。

配置构造的 SQLite service 在单个 worker job 内读取全部 namespace 的发布物；runtime
不消费取消后的迟到结果。生成仅由宿主显式调用 `refresh_overview()`，运行时采用过程不生成。

## Factory

`ToolBridge` 的内部 Sub Agent adapters 分别提供 raw-only continuation prepare 与专用执行，
只在 bridge 从现有 run/call ID 构造 `SubagentParentCall`。它们不读取 store、不新增 context
identity，也不改变普通 file read state。Runtime 在两处整批 preflight 前点查 link 或存储的
outer response，使用 raw-only prepare 保留模型顺序；subagent 作为现有并发规则中的串行边界。
Linked WAITING/terminal 分别调用 commit port 的 rebind/finalize，不创建 parent effect claim。
ACTIVE 与 WAITING continuation 共用结果 cursor 投影，WAITING 只委托最终结果归一化。
Special branch 的 timeout 由 harness 按 child admission absolute 时间管理；runtime 不套
普通工具 timeout。Child await 后先检查 parent cancellation/deadline，再 rebind/finalize。
只有 fresh dispatch 发布 `tool.started`，linked recovery 保留原 logical start。

内部 `_assembly.py` 统一装配 context、skills、provider 与工具。ROOT 接收已加载的路由/port
bundle 才注册 `subagent`；CHILD 始终排除它。唯一 boundary resolver 选择父子 workspace 的
较窄目录，不相交时报配置错误，并组合实际 parent policy 与 child 默认 policy。
配置 `tools.subagent` 时要求使用 `AgentRunner.from_config*()`，而非低层
`RuntimeFactory.from_config*()`，因为委派需要完整 lifecycle owner。

Factory 接收可选 `context_access: ContextAccessPort`（定义于
[`iris.tools.context_access`](../tools/context_access.py)）。默认 `context_policy.enabled=true`
要求提供它；缺少时装配抛出 `IrisConfigError`。完整 `AgentRunner` 自动提供此依赖；直接使用
低层工厂时由宿主实现，或显式配置 `context_policy.enabled: false` 关闭回读工具。下例的
`provider` 与 `access` 均由宿主提供：

```python
from iris.runtime import RuntimeFactory

runtime = RuntimeFactory.from_config_path(
    "agent.yaml", provider=provider, context_access=access
)
```

Factory 不读取或创建 lifecycle database。`agent.yaml` 的 `session` 配置由 harness composition
解释；直接调用 Factory 时该字段不会产生持久化副作用。

`goal.enabled` 同样要求完整 `AgentRunner`，独立 Factory 会明确拒绝。ROOT 装配接收
harness 注入的 `GoalService`，在创建工具 view 前注册 `get_goal` / `report_goal`；两者
非 deferred、结果保留策略为 `keep`，名称冲突转为 `IrisConfigError`。GoalContextSource
组合原宿主 source，每主模型步仅采集一次，并保留宿主贡献的 required/priority。
目标投影作为 required contribution 进入现有请求预算；执行循环仍只消费普通工具和动态快照，
不负责目标状态转换或跨 Run 续跑。关闭开关时，即使传入 service 也不会挂载 Goal；CHILD
显式启用则拒绝，默认 child 不继承父目标。详见 [goal](../goal/README.md)。
同一目标每步读取最新完整正文和版本，旧目标 Run 不接收替换目标的正文；无法容纳 required
文本时使用既有上下文预算错误，不截短目标。report_goal 只产生普通 ToolResult 中的申报，
终态结算才决定目标状态；主模型声明完成不等于独立验收。

Factory 会先解析 `permissions.workspace`，再构建基础 context 和用户声明的工具。若
`skills.enabled: true`，它以该 workspace 做一次项目级发现快照：非空结果会追加
`available_skills` system slot，并在创建 `ToolRegistryView` / `ToolExecutor` 前注册共享同一
registry 的 `load_skill`。关闭 Skill 或发现结果为空时会精确绕过 catalog 和 loader，不改变
原有 context/tool 形状；每个 factory/runtime 实例内不自动刷新快照。

`RuntimeEnvironment.skill_registry` 保存这个共享目录快照。`load_skill` 每次读取登记路径的当前文本，
返回含 frontmatter 的前 1000 行，不重新解析 frontmatter。文件编辑无需新 run；名称、描述与路径的
目录更新仍需重新构造 runtime，因此旧 catalog 描述可以与返回文件中的新描述并存。

`skills.root` 越出 workspace、`skills.require` 缺失，或 `load_skill` 与用户工具名称/别名冲突，
都会在装配阶段转为 `IrisConfigError` 并 fail closed。完整契约见
[`iris.skill`](../skill/README.md)。

## 公开接口

包级导出包括 `AgentRuntime`、`RuntimeFactory`、`RuntimeEnvironment`、
`RuntimeEventSink`、
`RuntimeStreamEvent`、`ContextPreparation`、`ContextStage`、`ContextDecision`、assembler/tool bridge、
`RuntimeSteeringPort`、`SteeringInput`，以及
activation/commit-port contracts。完整 Run 的启动、恢复、取消与结果查询由
[`iris.harness.AgentRunner`](../harness/README.md) 提供。
共同协议 `CompletionProvider`、`StreamingProvider` 及 `streaming_provider_for()` 从
`iris.providers` 导入；runtime 不重复导出 provider 协议。

## 验证

正文减载的定向用例见 `tests/runtime/test_context_projection.py` 与
`tests/harness/test_context_pruning.py`，分别检查纯请求投影以及实际调用、原文保存和回读。
动态采集与选材见 `tests/runtime/test_context_source.py`、`tests/runtime/test_context_selection.py`
及 `tests/harness/test_context_source_integration.py`，覆盖步骤与恢复、预算顺序和真实 runner 接线。
工具 Hooks 接线见 `tests/runtime/test_tool_hooks.py`，覆盖身份与 claim、STOP/steer、反馈提交、
后置控制和并发脚本清理；通用后置控制由 `test_tool_post_control.py` 验证。
`test_extensions_assembly.py` 验证四个公开入口、YAML/SDK 顺序、实例复用和准备失败清理。
按需工具定义见 `tests/runtime/test_deferred_selection.py` 与
`tests/harness/test_deferred_tool_context.py`，覆盖发现排序、强制工具、session 隔离和批次恢复。

```bash
uv run pytest tests/runtime
uv run ruff check src/iris/runtime tests/runtime
uv run mypy src/iris/runtime
```

使用与设计：[整体架构](../../../docs/design/architecture.md) · [上下文工程](../../../docs/design/context-engineering.md) · [运行参考](../../../docs/reference/runtime.md)。
