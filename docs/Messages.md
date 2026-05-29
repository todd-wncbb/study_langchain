# LangChain Messages 详解

> 本文档介绍 LangChain 中 Messages（消息）的设计思想、核心类型与常见用法。
> 源码位于 `langchain-core` 包的 `langchain_core.messages` 模块。

---

## 目录

- [1. 什么是 Messages](#1-什么是-messages)
- [2. 核心概念](#2-核心概念)
- [3. 基础消息类型](#3-基础消息类型)
- [4. 工具调用相关消息](#4-工具调用相关消息)
- [5. Content Blocks — 多模态内容](#5-content-blocks--多模态内容)
- [6. Message Chunks — 流式块](#6-message-chunks--流式块)
- [7. 消息转换与表示](#7-消息转换与表示)
- [8. 消息工具函数](#8-消息工具函数)
- [9. 与 Prompt / LLM 的关系](#9-与-prompt--llm-的关系)
- [10. 完整实战示例](#10-完整实战示例)
- [11. 类型体系总览](#11-类型体系总览)
- [12. 最佳实践](#12-最佳实践)

---

## 1. 什么是 Messages

在 LangChain 中，**Message（消息）** 是 Chat 模型输入输出的基本单元。一次对话就是一条 **消息列表**：

```
[
  SystemMessage("你是助手"),
  HumanMessage("你好"),
  AIMessage("你好！有什么可以帮你的？"),
  HumanMessage("讲个笑话"),
  AIMessage("为什么程序员..."),
]
```

与 Prompt 模板的关系：

| 概念 | 作用 | 时机 |
|------|------|------|
| **PromptTemplate** | 带 `{变量}` 的模板，format 后生成消息 | 调用前构造 |
| **Message** | 格式化后的具体消息对象 | 传给 LLM 的实际输入/输出 |

数据流：

```
变量 dict → ChatPromptTemplate.invoke() → list[BaseMessage] → ChatModel.invoke() → AIMessage
```

**Messages 是对话的状态载体**：多轮对话、工具调用、多模态输入，都通过不同类型的 Message 表达。

---

## 2. 核心概念

### 2.1 BaseMessage

所有消息类型的基类，继承自 `Serializable`：

```python
class BaseMessage(Serializable):
    content: str | list[str | dict]   # 消息内容
    additional_kwargs: dict           # 额外数据（如 provider 原始 tool call）
    response_metadata: dict           # 响应元数据（token 数、model 名等）
    type: str                         # 消息类型标识（"human", "ai", "system"...）
    name: str | None                  # 可选名称（多 agent 场景区分说话者）
    id: str | None                    # 可选唯一 ID
```

核心属性说明：

| 字段 | 用途 |
|------|------|
| `content` | 正文，可以是纯字符串，或多模态 block 列表 |
| `additional_kwargs` | Provider 原始字段，一般不需要手动操作 |
| `response_metadata` | 模型返回的元信息，如 `token_usage`、`model_provider` |
| `type` | 序列化/反序列化时的类型标识 |
| `id` | 消息唯一 ID，用于 `RemoveMessage`、tracing 等 |

### 2.2 content vs content_blocks

LangChain 1.0+ 引入标准化的 **ContentBlock** 抽象。每条消息的 `content` 可以是：

```python
# 纯文本（最常见）
HumanMessage(content="Hello")

# 多模态 block 列表
HumanMessage(content=[
    {"type": "text", "text": "What's in this image?"},
    {"type": "image", "url": "https://example.com/cat.png"},
])

# 使用 content_blocks 参数（类型更严格）
HumanMessage(content_blocks=[
    {"type": "text", "text": "What's in this image?"},
    {"type": "image", "url": "https://example.com/cat.png", "mime_type": "image/png"},
])
```

通过 `message.content_blocks` 属性，无论 content 是字符串还是 provider 特定格式，都能统一解析为标准 ContentBlock 列表。

### 2.3 对话的基本结构

大多数 Chat 模型期望的消息顺序：

```
SystemMessage（可选，通常在最前）
  ↓
HumanMessage
  ↓
AIMessage（可能含 tool_calls）
  ↓
ToolMessage（工具结果，对应 tool_call_id）
  ↓
AIMessage（模型基于工具结果的回复）
  ↓
HumanMessage（下一轮用户输入）
  ...
```

---

## 3. 基础消息类型

### 3.1 SystemMessage — 系统指令

用于设定 AI 的行为、角色和约束，通常放在对话最前面：

```python
from langchain_core.messages import SystemMessage

msg = SystemMessage(content="You are a helpful Python programming assistant.")
```

特点：
- 一般只有一条，位于消息列表开头
- 不参与用户可见的对话轮次
- 部分模型（如 OpenAI o1 系列）对 system 消息有特殊处理

### 3.2 HumanMessage — 用户输入

表示来自用户的消息：

```python
from langchain_core.messages import HumanMessage

msg = HumanMessage(content="How do I use asyncio in Python?")

# 带名称（多 agent 场景）
msg = HumanMessage(content="Analyze this data", name="analyst_agent")
```

在 OpenAI API 中对应 `role: "user"`；LangChain 统一使用 `HumanMessage`，内部由各 partner 包转换。

### 3.3 AIMessage — 模型输出

Chat 模型的返回值类型：

```python
from langchain_core.messages import AIMessage

msg = AIMessage(content="Here's how to use asyncio...")

# 含 token 用量
msg = AIMessage(
    content="Hello!",
    usage_metadata={
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    },
)
```

AIMessage 特有字段：

| 字段 | 说明 |
|------|------|
| `tool_calls` | 模型请求调用的工具列表 |
| `invalid_tool_calls` | 解析失败的 tool call |
| `usage_metadata` | 标准化 token 用量 |

```python
# 访问 token 用量
response = llm.invoke(messages)
print(response.usage_metadata)
# → {'input_tokens': 42, 'output_tokens': 128, 'total_tokens': 170}
```

### 3.4 ChatMessage — 自定义角色

当标准角色（system/human/ai）不够用时，可指定任意 `role`：

```python
from langchain_core.messages import ChatMessage

msg = ChatMessage(content="I'll handle the backend.", role="backend_dev")
msg = ChatMessage(content="I'll handle the frontend.", role="frontend_dev")
```

适用于支持自定义 role 的模型或模拟多 agent 对话。

### 3.5 FunctionMessage（已 deprecated）

旧版 function calling 的返回类型，已被 `ToolMessage` 取代。新代码请使用 `ToolMessage`。

---

## 4. 工具调用相关消息

工具调用（Tool Calling）是对话中特殊的消息序列，涉及 `AIMessage.tool_calls` 和 `ToolMessage`。

### 4.1 完整工具调用流程

```
HumanMessage("北京今天天气怎么样？")
        ↓ llm.invoke (bind_tools)
AIMessage(content="", tool_calls=[
    {"name": "get_weather", "args": {"city": "北京"}, "id": "call_abc123"}
])
        ↓ 执行工具
ToolMessage(content="晴，25°C", tool_call_id="call_abc123")
        ↓ llm.invoke (继续对话)
AIMessage(content="北京今天晴，气温 25°C。")
```

### 4.2 AIMessage 中的 tool_calls

```python
from langchain_core.messages import AIMessage

ai_msg = AIMessage(
    content="",
    tool_calls=[
        {
            "name": "get_weather",
            "args": {"city": "北京"},
            "id": "call_abc123",
            "type": "tool_call",
        }
    ],
)
```

`ToolCall` 结构：

| 字段 | 说明 |
|------|------|
| `name` | 工具名称 |
| `args` | 工具参数字典 |
| `id` | 唯一 ID，用于与 ToolMessage 关联 |
| `type` | 固定为 `"tool_call"` |

也可使用工厂函数：

```python
from langchain_core.messages import tool_call

tc = tool_call(name="search", args={"query": "LangChain"}, id="call_xyz")
```

### 4.3 ToolMessage — 工具执行结果

```python
from langchain_core.messages import ToolMessage

tool_msg = ToolMessage(
    content="晴，25°C，湿度 60%",
    tool_call_id="call_abc123",  # 必须与 AIMessage.tool_calls[].id 对应
)
```

特有字段：

| 字段 | 说明 |
|------|------|
| `tool_call_id` | 对应的 tool call ID（必填） |
| `artifact` | 不发给模型的完整输出（如图表、原始 JSON） |
| `status` | `"success"` 或 `"error"` |

**artifact 用法**：只把摘要发给模型，完整数据留在 artifact 供后续代码使用：

```python
full_result = {
    "stdout": "Correlation is 0.85",
    "chart_base64": "/9j/4gIcSU...",
}

ToolMessage(
    content=full_result["stdout"],       # 模型看到的
    artifact=full_result,                # 代码侧保留完整数据
    tool_call_id="call_abc123",
)
```

### 4.4 并行工具调用

模型可在一条 AIMessage 中请求多个工具，每个 ToolMessage 用 `tool_call_id` 区分：

```python
AIMessage(tool_calls=[
    {"name": "get_weather", "args": {"city": "北京"}, "id": "call_1"},
    {"name": "get_weather", "args": {"city": "上海"}, "id": "call_2"},
])

ToolMessage(content="晴 25°C", tool_call_id="call_1")
ToolMessage(content="多云 22°C", tool_call_id="call_2")
```

---

## 5. Content Blocks — 多模态内容

LangChain 1.0 引入 **ContentBlock** 标准，统一不同 Provider 的多模态格式。

### 5.1 设计动机

各 LLM Provider 的多模态 API 格式互不兼容。ContentBlock 提供 Provider 无关的标准表示，各 partner 包负责双向转换。

### 5.2 标准 ContentBlock 类型

| 类型 | 说明 |
|------|------|
| `TextContentBlock` | 文本，`{"type": "text", "text": "..."}` |
| `ImageContentBlock` | 图片，支持 url / base64 |
| `AudioContentBlock` | 音频 |
| `VideoContentBlock` | 视频 |
| `FileContentBlock` | 文件 |
| `ReasoningContentBlock` | 推理过程（如 Claude extended thinking） |
| `ToolCall` / `InvalidToolCall` | 工具调用 block |
| `NonStandardContentBlock` | 尚未标准化的 provider 特定数据 |

### 5.3 多模态 HumanMessage 示例

```python
from langchain_core.messages import HumanMessage

# 图文混合
msg = HumanMessage(content=[
    {"type": "text", "text": "What's in this image?"},
    {
        "type": "image",
        "url": "https://example.com/cat.png",
        "mime_type": "image/png",
    },
])

# Base64 图片
msg = HumanMessage(content=[
    {"type": "text", "text": "Describe this image"},
    {
        "type": "image",
        "base64": "/9j/4AAQSkZJRg...",
        "mime_type": "image/jpeg",
    },
])
```

### 5.4 使用工厂函数

```python
from langchain_core.messages.content import create_text_block, create_image_block

msg = HumanMessage(content=[
    create_text_block("What's in this image?"),
    create_image_block(url="https://example.com/cat.png", mime_type="image/png"),
])
```

### 5.5 content_blocks 属性

无论 content 是字符串还是 provider 特定 dict，都可通过 `content_blocks` 统一访问：

```python
msg = HumanMessage(content="Hello")
blocks = msg.content_blocks
# → [{"type": "text", "text": "Hello"}]

ai_msg = llm.invoke([msg])
for block in ai_msg.content_blocks:
    if block["type"] == "text":
        print(block["text"])
    elif block["type"] == "reasoning":
        print("Reasoning:", block["reasoning"])
```

---

## 6. Message Chunks — 流式块

流式调用时，模型逐块返回 `*MessageChunk`，可拼接成完整 Message。

### 6.1 Chunk 类型

每种 Message 都有对应的 Chunk 变体：

| 完整 Message | Chunk 变体 |
|-------------|-----------|
| `HumanMessage` | `HumanMessageChunk` |
| `AIMessage` | `AIMessageChunk` |
| `SystemMessage` | `SystemMessageChunk` |
| `ToolMessage` | `ToolMessageChunk` |

### 6.2 流式接收与拼接

```python
from langchain_core.messages import AIMessageChunk

chunks = []
for chunk in llm.stream("Tell me a story"):
    print(chunk.content, end="", flush=True)
    chunks.append(chunk)

# 拼接为完整 AIMessage
full_message = chunks[0]
for chunk in chunks[1:]:
    full_message = full_message + chunk

print(full_message.content)  # 完整文本
```

Chunk 支持 `+` 运算符拼接：

```
AIMessageChunk(content="Hello") + AIMessageChunk(content=" World")
= AIMessageChunk(content="Hello World")
```

### 6.3 流式 Tool Call

流式场景下 tool call 以 `ToolCallChunk` 逐块到达，拼接后解析为完整 `ToolCall`：

```python
for chunk in llm.stream(messages):
    if chunk.tool_call_chunks:
        print(chunk.tool_call_chunks)  # 逐步拼合 args JSON
```

---

## 7. 消息转换与表示

LangChain 提供灵活的消息表示格式，便于在不同场景间转换。

### 7.1 MessageLikeRepresentation

以下格式均可被自动转换：

```python
MessageLikeRepresentation = (
    BaseMessage           # 1. 已是 Message 对象
    | list[str]           # 2. OpenAI 格式 ["human", "content"]
    | tuple[str, str]     # 3. 元组 ("human", "content")
    | str                 # 4. 纯字符串 → HumanMessage
    | dict[str, Any]      # 5. dict 格式
)
```

### 7.2 convert_to_messages

统一转换为 `list[BaseMessage]`：

```python
from langchain_core.messages import convert_to_messages

# 元组格式
msgs = convert_to_messages([
    ("system", "You are helpful."),
    ("human", "Hello!"),
    ("ai", "Hi there!"),
])

# 混合格式
msgs = convert_to_messages([
    SystemMessage(content="You are helpful."),
    ("human", "What's 2+2?"),
    AIMessage(content="4"),
])

# 纯字符串 → HumanMessage
msgs = convert_to_messages("Hello!")
# → [HumanMessage(content="Hello!")]

# OpenAI dict 格式
msgs = convert_to_messages([
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi!"},
])
```

### 7.3 序列化

Message 支持 JSON 序列化，便于持久化和传输：

```python
from langchain_core.messages import message_to_dict, messages_from_dict

# 单条消息 → dict
d = message_to_dict(HumanMessage(content="Hello"))
# → {"type": "human", "data": {"content": "Hello", "type": "human", ...}}

# 批量
dicts = messages_to_dict([msg1, msg2])
restored = messages_from_dict(dicts)
```

也可使用 LangChain 通用序列化：

```python
from langchain_core.load import dumpd, load

serialized = dumpd(ai_message)
restored = load(serialized)
```

### 7.4 RemoveMessage — 删除历史消息

在 LangGraph 等状态管理场景中，用 `RemoveMessage` 标记要删除的消息：

```python
from langchain_core.messages import RemoveMessage

# 删除 id 为 "msg-123" 的消息
RemoveMessage(id="msg-123")
```

---

## 8. 消息工具函数

`langchain_core.messages` 提供多个实用工具，且均支持 Runnable 调用（不传参数时返回 `RunnableLambda`）。

### 8.1 filter_messages — 过滤消息

```python
from langchain_core.messages import (
    filter_messages,
    SystemMessage, HumanMessage, AIMessage,
)

messages = [
    SystemMessage("You are helpful."),
    HumanMessage("Hello", id="msg-1", name="user"),
    AIMessage("Hi!", id="msg-2", name="assistant"),
    HumanMessage("How are you?", id="msg-3"),
]

# 按类型过滤
filter_messages(messages, include_types=[SystemMessage, HumanMessage])

# 按 name 过滤
filter_messages(messages, include_names=["user", "assistant"])

# 排除特定 id
filter_messages(messages, exclude_ids=["msg-2"])

# 排除所有 tool call 相关消息
filter_messages(messages, exclude_tool_calls=True)
```

作为 Runnable 使用：

```python
filter_runnable = filter_messages(include_types=[HumanMessage, AIMessage])
filtered = filter_runnable.invoke(messages)
```

### 8.2 trim_messages — 截断历史

控制 context 长度，避免超出模型 token 限制：

```python
from langchain_core.messages import trim_messages
from langchain_openai import ChatOpenAI

trimmed = trim_messages(
    messages,
    max_tokens=1000,
    strategy="last",                          # 保留最后的消息
    token_counter=ChatOpenAI(model="gpt-4o"), # 精确 token 计数
    include_system=True,                      # 保留 SystemMessage
    start_on="human",                         # 确保从 HumanMessage 开始
)
```

常用参数：

| 参数 | 说明 |
|------|------|
| `max_tokens` | 最大 token 数 |
| `strategy` | `"last"` 保留最新 / `"first"` 保留最早 |
| `token_counter` | 计数函数、LLM 或 `"approximate"` |
| `include_system` | 是否始终保留 SystemMessage |
| `start_on` | 截断后第一条消息的类型（通常 `"human"`） |
| `allow_partial` | 是否允许截断单条消息的部分内容 |

快速近似计数（适合热路径）：

```python
trim_messages(messages, max_tokens=2000, token_counter="approximate")
```

### 8.3 merge_message_runs — 合并连续同类型消息

```python
from langchain_core.messages import merge_message_runs

# 合并连续的同 role 消息
merged = merge_message_runs([
    HumanMessage("Hello"),
    HumanMessage("How are you?"),  # 与上一条合并
    AIMessage("I'm fine!"),
])
# → [HumanMessage("Hello\n\nHow are you?"), AIMessage("I'm fine!")]
```

### 8.4 get_buffer_string — 转为可读字符串

```python
from langchain_core.messages import get_buffer_string

text = get_buffer_string(messages)
# → "System: You are helpful.\nHuman: Hello\nAI: Hi there!"
```

---

## 9. 与 Prompt / LLM 的关系

### 9.1 Prompt → Messages

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}."),
    ("human", "{question}"),
])

# invoke 返回 ChatPromptValue，本质是包装了 messages
prompt_value = prompt.invoke({"role": "coder", "question": "What is Python?"})
messages = prompt_value.to_messages()
# → [SystemMessage(...), HumanMessage(...)]
```

### 9.2 Messages → LLM

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")

# 直接传消息列表
response = llm.invoke([
    SystemMessage("You are helpful."),
    HumanMessage("Hello!"),
])
# → AIMessage(content="Hello! How can I help you today?")
```

LLM 的 `invoke` 接受：
- `list[BaseMessage]`
- `str`（自动包装为 HumanMessage）
- `PromptValue`（自动调用 `to_messages()`）

### 9.3 完整 LCEL 链

```python
chain = prompt | llm | StrOutputParser()

# 内部数据流：
# dict → ChatPromptValue → list[BaseMessage] → AIMessage → str
```

### 9.4 手动管理对话历史

```python
history = [
    SystemMessage("You are a helpful assistant."),
]

def chat(user_input: str) -> str:
    history.append(HumanMessage(user_input))
    response = llm.invoke(history)
    history.append(response)
    return response.content

chat("My name is Alice")
chat("What's my name?")  # 模型记得 Alice
```

生产环境更推荐 `RunnableWithMessageHistory` 或 LangGraph 的 checkpoint 机制。

---

## 10. 完整实战示例

### 10.1 基础对话

```python
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")

messages = [
    SystemMessage("You are a concise Python tutor."),
    HumanMessage("What is a list comprehension?"),
]

response = llm.invoke(messages)
print(response.content)

# 继续对话
messages.append(response)
messages.append(HumanMessage("Show me an example."))
response2 = llm.invoke(messages)
```

### 10.2 工具调用

```python
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"{city}: Sunny, 25°C"

llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools([get_weather])

messages = [HumanMessage("北京今天天气怎么样？")]
ai_msg = llm_with_tools.invoke(messages)

if ai_msg.tool_calls:
    messages.append(ai_msg)
    for tc in ai_msg.tool_calls:
        result = get_weather.invoke(tc["args"])
        messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
    final = llm_with_tools.invoke(messages)
    print(final.content)
```

### 10.3 多模态对话

```python
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")

msg = HumanMessage(content=[
    {"type": "text", "text": "What's in this image?"},
    {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}},
])

response = llm.invoke([msg])
print(response.content)
```

### 10.4 流式输出

```python
from langchain_core.messages import HumanMessage

messages = [HumanMessage("Write a short poem about coding.")]

print("AI: ", end="")
for chunk in llm.stream(messages):
    print(chunk.content, end="", flush=True)
print()
```

### 10.5 截断长对话历史

```python
from langchain_core.messages import trim_messages, HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")

long_history = [
    SystemMessage("You are helpful."),
    HumanMessage("Question 1"), AIMessage("Answer 1"),
    HumanMessage("Question 2"), AIMessage("Answer 2"),
    # ... 很多轮对话
    HumanMessage("Latest question"),
]

trimmed = trim_messages(
    long_history,
    max_tokens=2000,
    strategy="last",
    token_counter="approximate",
    include_system=True,
    start_on="human",
)

response = llm.invoke(trimmed)
```

---

## 11. 类型体系总览

```
Serializable
└── BaseMessage                          # 所有消息基类
    ├── SystemMessage                    # 系统指令 ★★
    ├── HumanMessage                     # 用户输入 ★★★
    ├── AIMessage                        # 模型输出 ★★★
    │   ├── tool_calls: list[ToolCall]
    │   ├── invalid_tool_calls
    │   └── usage_metadata
    ├── ToolMessage                      # 工具结果 ★★
    │   ├── tool_call_id (required)
    │   ├── artifact
    │   └── status
    ├── ChatMessage                      # 自定义 role
    ├── FunctionMessage                  # 已 deprecated
    ├── RemoveMessage                    # 删除标记（LangGraph）
    └── BaseMessageChunk                 # 流式块基类
        ├── SystemMessageChunk
        ├── HumanMessageChunk
        ├── AIMessageChunk               # 含 tool_call_chunks
        ├── ToolMessageChunk
        └── ChatMessageChunk

ToolCall (TypedDict)                     # 工具调用请求
ToolCallChunk (TypedDict)                # 流式工具调用块

ContentBlock (Union)                     # 标准内容块
├── TextContentBlock
├── ImageContentBlock
├── AudioContentBlock / VideoContentBlock
├── ReasoningContentBlock
├── ToolCall / InvalidToolCall
└── NonStandardContentBlock

工具函数（langchain_core.messages）
├── convert_to_messages()                # 格式转换 ★★
├── filter_messages()                    # 过滤
├── trim_messages()                      # 截断 ★★
├── merge_message_runs()                 # 合并
├── get_buffer_string()                  # 转字符串
├── message_to_dict() / messages_from_dict()  # 序列化
└── message_chunk_to_message()           # Chunk → Message
```

---

## 12. 最佳实践

### 使用标准 Message 类型，而非原始 dict

```python
# ✅ 推荐
messages = [HumanMessage("Hello"), AIMessage("Hi!")]

# ❌ 避免（除非需要 convert_to_messages）
messages = [{"role": "user", "content": "Hello"}]
```

需要兼容 OpenAI 格式时，用 `convert_to_messages` 统一转换。

### System 与 Human 分离

```python
# ✅ 指令放 SystemMessage，用户输入放 HumanMessage
[SystemMessage("You are a code reviewer."), HumanMessage(user_code)]

# ❌ 把指令混在用户消息里
[HumanMessage(f"You are a code reviewer. Review this: {user_code}")]
```

### ToolMessage 必须对应 tool_call_id

```python
# ✅ id 匹配
AIMessage(tool_calls=[{"name": "search", "args": {}, "id": "call_1"}])
ToolMessage(content="result", tool_call_id="call_1")

# ❌ 缺少 tool_call_id 或 id 不匹配
ToolMessage(content="result")
```

### 控制历史长度

长对话务必截断，避免超出 context window 和成本失控：

```python
trimmed = trim_messages(
    history,
    max_tokens=4000,
    strategy="last",
    token_counter="approximate",
    include_system=True,
    start_on="human",
)
```

### 用 artifact 分离模型输入与完整数据

工具返回大量数据时，只把摘要给模型：

```python
ToolMessage(
    content=summary_for_model,
    artifact=full_data_for_code,
    tool_call_id=tc["id"],
)
```

### 生产环境用框架管理历史

手动维护 `list[BaseMessage]` 适合原型；生产推荐：

- `RunnableWithMessageHistory` — 简单多轮对话
- LangGraph + Checkpointer — 复杂 agent 状态管理

### 流式场景正确处理 Chunk

```python
# ✅ 拼接 chunks
full = chunk1 + chunk2 + chunk3

# 或使用 LangChain 内置聚合
from langchain_core.output_parsers import StrOutputParser
text = StrOutputParser().invoke(list(llm.stream(input)))
```

---

## 参考

- 源码：`libs/core/langchain_core/messages/`
- ContentBlock：`libs/core/langchain_core/messages/content.py`
- 相关文档：同目录下的 `Runnable.md`、`Prompt.md`
- 官方文档：[Messages](https://docs.langchain.com/oss/python/langchain/messages)
