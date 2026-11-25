[English](README.en.md)

# iris.context

`working_memory.py` 负责会话 JSON 工作记忆的边界解析、批量更新和必选快照投影。
工具入口位于 `iris.tools.working_memory`，runtime 每步直接采集文件。
配置、文件格式和使用方式见[会话工作记忆参考](../../../docs/reference/context.md#会话工作记忆)。

`iris.context` 把声明式 YAML 或 Python 对象渲染为三条固定位置的 context
消息：

- `system`：必定输出的 system 消息。
- `memory`：可选的 user 消息，`sender="context"`。
- `before_current_input`：可选的 user 消息，`sender="context"`。

`ContextBuilder` 负责以上三类固定消息。本包另提供宿主动态快照的 typed 接口与渲染；
运行时负责采集、选材、插入 history 后的临时消息以及完整 `LLMRequest` 装配。

## 架构与流程

```mermaid
flowchart LR
    YAML["context.yaml"] --> Loader["load_context_build_input(path)"]
    Python["Python 直接构造"] --> Input["ContextBuildInput<br/>三个 ContextSection"]
    Loader --> Input
    Input --> Slots["过滤 enabled<br/>按 (order, name) 排序"]
    Slots --> Render["默认 XML<br/>或 Jinja2 模板"]
    Render --> Limit["校验 len(text)<br/>不超过 max_chars"]
    Limit --> Output["ContextBuildOutput<br/>三个固定位置的 Msg"]
```

`models.py` 定义 slot、section、输入和输出；`config.py` 负责 YAML
加载与模板路径解析；`builder.py` 负责编排过滤、排序、渲染和字符上限；
`renderer.py` 提供默认 XML 渲染；文件模板由共享的
[`iris.utils.TemplateRenderer`](../utils/README.md) 渲染。
独立 `ContextBuilder` 默认继续读取模板文件更新。Runtime 装配会注入冻结的 renderer，
在构造时固定三个 section 的模板目录及可加载依赖；动态 slots 仍在每次 `build()` 传入，
不会随模板正文一起缓存。新 runtime 才采用模板编辑，独立 SDK 的读取语义不变。
[`source.py`](source.py) 定义 `ContextSource` 与 frozen dataclass 快照；它不读 store，也不拥有
模型调用、运行控制或总 token 预算。

## 快速入门

### Python

```python
from iris.context import (
    ContextBuilder,
    ContextBuildInput,
    ContextSection,
    ContextSlot,
)

input_data = ContextBuildInput(
    system=ContextSection(
        slots=[
            ContextSlot(
                name="base_instructions",
                content="你是一个本地文件助手。",
            )
        ]
    ),
    memory=ContextSection(
        slots=[
            ContextSlot(
                name="memory",
                content="用户偏好简洁回答。",
                attributes={"source": "sqlite"},
            )
        ]
    ),
    before_current_input=ContextSection(
        slots=[
            ContextSlot(
                name="environment_state",
                content={"cwd": "J:/repo", "dirty": False},
            )
        ]
    ),
)

output = ContextBuilder().build(input_data)

print(output.system.text)
if output.memory is not None:
    print(output.memory.text)
if output.before_current_input is not None:
    print(output.before_current_input.text)
```

默认渲染结果的根元素分别为：

```xml
<system_context>...</system_context>
<memory_context>...</memory_context>
<before_current_input_context>...</before_current_input_context>
```

根元素不附带额外属性。

### YAML

```yaml
system:
  max_chars: 2000
  slots:
    - name: base_instructions
      content: 你是一个本地文件助手。
      order: 10

memory:
  max_chars: 1000
  slots:
    - name: memory
      content: 用户偏好简洁回答。
      attributes:
        source: yaml

before_current_input:
  slots:
    - name: environment_state
      content:
        cwd: J:/repo
        dirty: false
```

```python
from iris.context import ContextBuilder, load_context_build_input

input_data = load_context_build_input("context.yaml")
output = ContextBuilder().build(input_data)
```

YAML 顶层只允许 `system`、`memory`、`before_current_input`。`system`
必填，另外两段可选。

### 运行时追加 memory slot

使用 `with_memory_slots()` 可以在不修改已加载配置的情况下追加运行态内容。
如果 `memory` 缺失，方法会自动补成空 section：

```python
from iris.context import (
    ContextBuilder,
    ContextSlot,
    load_context_build_input,
)

loaded = load_context_build_input("context.yaml")
runtime_memory = ContextSlot(
    name="runtime_memory",
    content="本轮检索到的记忆。",
    attributes={"source": "runtime"},
)
runtime_input = loaded.with_memory_slots(runtime_memory)

output = ContextBuilder().build(runtime_input)
if output.memory is not None:
    print(output.memory.text)
```

## 宿主动态快照

将实现 `ContextSource` 的 Python 对象通过 `context_source=` 传给
`AgentRunner.from_config/from_config_path`，即可在每个主模型步骤提供当前应用状态。
这是独立于 `context.yaml` 三段的 SDK 接口，应用自行决定要提供哪些内容：

```python
from iris.context import ContextBuildScope, ContextContribution, ContextSnapshot


class EditorContext:
    """按 session 提供当前编辑器状态。"""

    def __init__(self, active_documents: dict[str, str]) -> None:
        """绑定宿主维护的当前文档表。"""
        self.active_documents = active_documents

    async def collect(self, scope: ContextBuildScope) -> ContextSnapshot:
        """返回本步骤的完整状态，缺失时返回空快照。"""
        document = self.active_documents.get(scope.session_id)
        if document is None:
            return ContextSnapshot()
        return ContextSnapshot(
            contributions=(
                ContextContribution(key="active_document", text=document),
                ContextContribution(
                    key="workspace",
                    text=str(scope.workspace_root),
                    required=False,
                    priority=20,
                ),
            )
        )


source = EditorContext({"session-a": "report.md"})
```

宿主更新 `source.active_documents` 后，下一个主模型步骤会重新采集。一次步骤中的预算规划与
最终请求共用一次采集结果；摘要与重试不会重新采集。无 source 不添加快照消息；空快照表示当前无
已提供状态，不沿用上次值。当前文档变化也不会自动改写用户原始任务目标。

| 接口 | 字段与约定 |
| --- | --- |
| `ContextBuildScope` | `session_id`、`run_id`、`step_index`、`workspace_root: Path`、`run_input: str` |
| `ContextContribution` | `key`、`text`、`required=True`、`priority=100`；同快照 key 由 source 保证唯一 |
| `ContextSnapshot` | `contributions: tuple[ContextContribution, ...] = ()`，表示完整当前快照 |
| `ContextSource` | 异步 `collect(scope) -> ContextSnapshot`；同 runner 的多个 session 可并发调用 |

只有 `required=False` 的条目可在请求压力下省略。priority 越高越优先保留，平手时先返回的
条目优先保留；运行时不根据正文猜测哪些约束可以删除。选中内容以一条 user 消息放在完整
历史之后，`sender="context"`、`metadata.context_kind="runtime_snapshot"`，不改变稳定 system。

BCI 在 run 输入阶段构建并与用户输入一起归档，表示任务发起背景；动态快照只描述本步骤
当前状态，不写入原始历史或 checkpoint，也不是摘要原料。需要日后精确回读的事实由宿主
通过普通工具结果或文件保存。恢复到 `before_model` 时重新采集；child 不继承 parent source。
完整预算、取消与失败语义见 [runtime 说明](../runtime/README.md#宿主动态上下文与选材)。

## 数据契约

### `ContextSlot`

```python
class ContextSlot(BaseModel):
    name: str
    content: Any
    order: int = 100
    attributes: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
```

- `name` 是默认 XML 的标签名；`attributes` 是该标签的属性。
- 标签名和属性名必须匹配
  `^[A-Za-z_][A-Za-z0-9_.-]*$`。
- `order` 必须是整数且不能是布尔值。
- `enabled=False` 的 slot 在渲染前被过滤。
- 启用的 slot 按 `(order, name)` 升序排列。

默认 XML renderer 对 `content` 的处理如下：

| 类型 | 渲染行为 |
| --- | --- |
| `str` | XML 转义后的文本 |
| `bool` | 小写 `true` 或 `false` |
| `int` / `float` | `str(value)` |
| `dict` | 按键的字符串值排序，渲染为带 `name` 属性的 `<item>` |
| `list` / `tuple` | 保持顺序，逐项渲染为 `<item>` |
| `None` | 空内容，外层元素使用自闭合形式 |
| 其他对象 | `str(value)` 后进行 XML 转义 |

文本和属性值都会进行 XML 转义；默认 renderer 不过滤不可见控制字符。这里的标签
用于组织 LLM 输入，不要求输出必须能被 XML parser 解析。
嵌套容器递归使用相同规则。

### `ContextSection`

```python
class ContextSection(BaseModel):
    template: Path | None = None
    max_chars: int | None = None
    slots: list[ContextSlot] = Field(default_factory=list)
```

- Python 直接构造时，`template` 必须是当前平台识别的绝对 `Path`。
- `max_chars` 必须是正整数且不能是布尔值。
- `slots` 是该固定消息位置的内容。
- `system` 必须至少包含一个启用的 slot。

直接构造带模板的 section：

```python
from pathlib import Path

from iris.context import ContextSection, ContextSlot

section = ContextSection(
    template=(Path.cwd() / "templates/system.xml.j2").resolve(),
    slots=[ContextSlot(name="instructions", content="保持回答简洁。")],
)
```

`memory` 或 `before_current_input` 缺失、为空，或者没有启用的 slot
时，对应输出为 `None`。这种情况下即使配置的模板不存在，也不会尝试打开或渲染模板。

Runtime 通过 `ContextBuilder.build(..., system_addendum=...)` 把已经采用的记忆概览追加到
system。Addendum 放在默认 XML 或自定义模板的完整渲染结果之后，再检查 system 的
`max_chars`，所以模板无需声明新 slot，实际输出仍只有一条 system 消息。
概览读取、选择和持久化由 runtime/lifecycle 负责；本包仅渲染传入文本。
`context.yaml` 的静态 memory section 和 `with_memory_slots()` 仍可独立使用。

`build()` 生成的 BCI 消息带有
`metadata.context_kind=before_current_input`，供压缩识别原始输入组；静态 memory 仍保持固定位置。
`build_before_current_input(section)` 允许 runtime 在输入阶段只构建 BCI，固定上下文留到模型请求时渲染。

### `ContextBuildInput`

```python
class ContextBuildInput(BaseModel):
    system: ContextSection
    memory: ContextSection | None = None
    before_current_input: ContextSection | None = None

    def with_memory_slots(self, *slots: ContextSlot) -> ContextBuildInput: ...
```

输入只包含三个固定 section，不接受额外字段。`with_memory_slots()`
返回追加运行态 memory slots 后的新输入，不修改原对象。

### `ContextBuildOutput`

```python
class ContextBuildOutput(BaseModel):
    system: Msg
    memory: Msg | None = None
    before_current_input: Msg | None = None
```

`system` 的 role 为 `system`。两个可选输出的 role 为 `user`，sender
均为 `CONTEXT_SENDER`。

## 模板渲染

配置 `ContextSection.template` 后，builder 使用
`iris.utils.TemplateRenderer`，否则使用默认 XML renderer。

模板只收到一个变量：`slots`。它是经过启用过滤、排序和 JSON 模式序列化后
得到的字典列表。`system`、`memory`、`version`、`metadata` 等名称不会注入模板。

```jinja2
{% autoescape true %}
<memory_context>
{% for slot in slots %}
  <entry name="{{ slot.name }}">{{ slot.content }}</entry>
{% endfor %}
</memory_context>
{% endautoescape %}
```

Jinja 环境使用 `StrictUndefined`，默认关闭自动转义，适用于纯文本和 Markdown。
生成 XML 的模板需像上例一样使用 `{% autoescape true %}`，或为需要转义的变量使用 `|e`；
默认 `ContextXmlRenderer` 仍自行转义正文和属性。Builder 对模板输出调用 `.strip()` 后
作为普通 prompt 文本使用。模板不存在、路径不是文件、编码、解析或运行时错误由 builder
转换为 `IrisContextError`。如果某个 slot 无法进行 JSON 模式序列化，builder 也会
抛出 `IrisContextError`，并附带 section、模板路径和底层错误。

模板渲染使用数据副本；模板 renderer 对传入上下文的修改不会改变原 section
或 slot。

独立构造的 `TemplateRenderer()` 按解析后的入口目录复用 Jinja Environment，保留 FileSystemLoader，
每次渲染都通过 `get_template()` 获取入口。Jinja 使用默认的进程内编译缓存和 `auto_reload=True`，
按文件 mtime 检测入口与实际使用依赖的变化；文件未变时复用编译结果，每次仍用当前数据生成文本。
同一 renderer 实例复用编译缓存，不保存最终 prompt，也不写入 Store 或 SQLite。

`include` / `import` / `extends` 支持 Jinja 原生动态文件名；依赖在分支实际执行时才加载。
使用独立文件 renderer 时，新增可选文件与优先候选文件可在下次渲染生效。修改实际使用的
模板导致语法错误、缺失或未定义变量时抛出 `IrisContextError`，不退回旧内容。
Runner/runtime 装配注入的 renderer 则读取构造期内存快照；同一实例跨 Run 复用冻结来源，
包括动态依赖与可选文件的缺失状态，磁盘编辑由新建 runner/runtime 采用。

`build()` 对没有启用 slot 的可选段直接返回 `None`，不会读取该段的模板。
`StrictUndefined` 与 `max_chars` 只在实际渲染时生效。

## 渲染后字符上限

`max_chars` 在完整文本渲染完成后检查：

```text
actual = len(rendered_text)
```

标签、属性、模板固定文本、换行和空白都计入长度。`actual == max_chars`
时通过；只有 `actual > max_chars` 才抛出 `IrisContextError`。错误上下文包含：

- `section`：`system`、`memory` 或 `before_current_input`
- `limit`：配置的 `max_chars`
- `actual`：完整渲染文本的实际字符数

超过上限时不会截断文本、丢弃内容或修改任何 slot。

## YAML 加载规则

```python
def load_context_build_input(path: str | Path) -> ContextBuildInput: ...
```

该函数只有 `path` 一个参数：

1. 以 UTF-8 读取并解析 YAML。
2. 要求顶层是对象，且只包含三个固定 section。
3. 将每个 section 的相对 `template` 按 `context.yaml` 所在目录解析为绝对路径。
4. 使用与 Python API 相同的模型完成字段校验。

绝对模板路径保持不变。任何未声明的顶层、section 或 slot 字段都会被拒绝，
不会进行历史配置字段迁移。

## 公共 API

`iris.context` 导出以下固定上下文与宿主快照接口：

| API | 用途 |
| --- | --- |
| `CONTEXT_SENDER` | 可选 context user 消息的 sender，值为 `"context"` |
| `ContextSlot` | 定义一个可排序、可禁用的结构化内容块 |
| `ContextSection` | 定义一个位置的模板、字符上限和 slot |
| `ContextBuildInput` | 汇总三个固定 section 的构建输入 |
| `ContextBuildOutput` | 返回三个固定位置的 `Msg` |
| `ContextBuilder` | 编排过滤、排序、渲染、校验和消息创建 |
| `ContextXmlRenderer` | 默认 XML section/slot renderer |
| `load_context_build_input` | 从 YAML 加载 `ContextBuildInput` |
| `ContextBuildScope` | 给宿主采集提供本步骤身份、workspace 和原始输入 |
| `ContextContribution` | 声明一项当前内容及 required/priority |
| `ContextSnapshot` | 本步骤的完整当前快照 |
| `ContextSource` | 宿主异步采集协议 |

文件模板 renderer 从 `iris.utils` 导入 `TemplateRenderer`。

### Builder 与 renderer 签名

```python
class ContextBuilder:
    def __init__(
        self,
        *,
        xml_renderer: ContextXmlRenderer | None = None,
        template_renderer: TemplateRenderer | None = None,
    ) -> None: ...

    def build(
        self, input_data: ContextBuildInput, *, system_addendum: str = ""
    ) -> ContextBuildOutput: ...

class ContextXmlRenderer:
    def render_section(
        self,
        root_tag: str,
        slots: list[ContextSlot],
    ) -> str: ...

    def render_slot(self, slot: ContextSlot) -> str: ...
```

## 异常

加载、构建和渲染阶段的主要失败统一使用
`iris.exceptions.IrisContextError`，包括：

- 配置文件读取、UTF-8 解码或 YAML 解析失败。
- 配置顶层结构、字段或模板路径校验失败。
- 模板不存在、不是文件、依赖缺失、变量未定义或渲染失败。
- 模板上下文无法序列化。
- 默认 XML 根标签不安全。
- 完整渲染文本超过 section 的 `max_chars`。

直接构造 Pydantic 模型时，字段约束失败表现为
`pydantic.ValidationError`；其中保留对应的 context 校验信息。

## 边界与非目标

`iris.context` 不负责：

- 拼接完整 prompt 或完整消息列表。
- 插入 history 或 current input。
- 生成 tools schema 或构建 `LLMRequest`。
- 查询 memory store。
- `token estimator`、跨 section 总预算或自动比例分配。
- 为历史契约提供兼容层。

## 维护与验证

| 修改内容 | 主要位置 | 对应测试 |
| --- | --- | --- |
| slot/section 约束、顺序、角色、字符上限与 XML 渲染 | `models.py`, `builder.py`, `renderer.py` | `tests/context/test_context_builder.py` |
| YAML、模板路径与 Jinja2 接入 | `config.py`, `builder.py` | `tests/context/test_context_config.py` |
| 模板加载、更新与转义策略 | `../utils/templating.py` | `tests/utils/test_templating.py` |
| 动态快照接口与消息渲染 | `source.py` | `tests/context/test_source.py` |

```bash
uv run pytest tests/context
uv run ruff check src/iris/context tests/context
```

使用与设计：[上下文用法](../../../docs/cookbook/context.md) · [上下文工程](../../../docs/design/context-engineering.md) · [Context 参考](../../../docs/reference/context.md)。
