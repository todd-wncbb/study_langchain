# LangChain Language Models 详解

> 本文档介绍 LangChain 中 Language Models（语言模型）的抽象与用法。
> 源码位于 `langchain-core` 的 `langchain_core.language_models` 模块。

---

## 目录

- [1. 概述](#1-概述)
- [2. 类型体系](#2-类型体系)
- [3. BaseChatModel — 对话模型](#3-basechatmodel--对话模型)
- [4. BaseLLM — 文本补全模型（Legacy）](#4-basellm--文本补全模型legacy)
- [5. 核心 API](#5-核心-api)
- [6. 增强方法](#6-增强方法)
- [7. Model Profile](#7-model-profile)
- [8. 与 LCEL 集成](#8-与-lcel-集成)
- [9. 实战示例](#9-实战示例)
- [10. 最佳实践](#10-最佳实践)

---

## 1. 概述

Language Model 是 LangChain 与 LLM 交互的核心抽象。所有模型集成（OpenAI、Anthropic 等）都实现 `langchain-core` 定义的接口。

LangChain 有两类语言模型：

| 类型 | 基类 | 输入 | 输出 | 状态 |
|------|------|------|------|------|
| **Chat Model** | `BaseChatModel` | Messages / PromptValue / str | `AIMessage` | ✅ 主流 |
| **LLM（Legacy）** | `BaseLLM` | str / PromptValue | `str` | 旧版，逐步淘汰 |

两者都继承 `BaseLanguageModel`，且都是 **Runnable**。

```
Prompt / Messages → LanguageModel.invoke() → AIMessage / str
```

Partner 包（如 `langchain-openai`）提供具体实现：`ChatOpenAI`、`ChatAnthropic` 等。

---

## 2. 类型体系

```
RunnableSerializable
└── BaseLanguageModel
    ├── BaseChatModel          # 对话模型 ★★★
    │   └── ChatOpenAI, ChatAnthropic, ...
    └── BaseLLM                # 文本补全（legacy）
        └── OpenAI (completion), ...
```

`LanguageModelInput` 支持：
- `str`
- `list[BaseMessage]`
- `PromptValue`（`StringPromptValue` / `ChatPromptValue`）

---

## 3. BaseChatModel — 对话模型

现代 LLM 几乎都是 Chat Model，通过消息列表交互。

### 3.1 基本调用

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

llm = ChatOpenAI(model="gpt-4o")

# 字符串（自动包装为 HumanMessage）
response = llm.invoke("Hello!")
print(response.content)

# 消息列表
response = llm.invoke([
    SystemMessage("You are a helpful assistant."),
    HumanMessage("What is LangChain?"),
])
print(response.content)  # AIMessage
```

### 3.2 流式

```python
for chunk in llm.stream("Tell me a joke"):
    print(chunk.content, end="", flush=True)
```

### 3.3 批量

```python
responses = llm.batch(["Hello", "Hi", "Hey"])
```

### 3.4 返回值 AIMessage

```python
response = llm.invoke("Hello")
print(response.content)           # 文本内容
print(response.tool_calls)        # 工具调用（如有）
print(response.usage_metadata)    # token 用量
print(response.response_metadata) # model 名、headers 等
```

---

## 4. BaseLLM — 文本补全模型（Legacy）

旧式「字符串进、字符串出」模型。新代码应优先使用 Chat Model。

```python
from langchain_openai import OpenAI

llm = OpenAI(model="gpt-3.5-turbo-instruct")
result = llm.invoke("Say hello")
print(result)  # str
```

`BaseLLM` 也接受 Messages，内部会格式化为字符串再调用底层 API。

---

## 5. 核心 API

| 方法 | 说明 |
|------|------|
| `invoke(input)` | 单次调用 |
| `ainvoke(input)` | 异步调用 |
| `stream(input)` | 流式输出 `MessageChunk` |
| `astream(input)` | 异步流式 |
| `batch(inputs)` | 批量并行 |
| `astream_events(input)` | 流式事件（tracing / UI） |

### stop 参数

```python
llm.invoke("Count to 10:", stop=[",", "\n"])
```

### 通用配置

```python
llm.invoke(
    "Hello",
    config={
        "tags": ["prod"],
        "metadata": {"user_id": "123"},
        "callbacks": [my_handler],
    },
)
```

### 缓存

```python
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

set_llm_cache(InMemoryCache())
llm = ChatOpenAI(model="gpt-4o", cache=True)
```

---

## 6. 增强方法

Chat Model 提供声明式增强，返回新 Runnable：

| 方法 | 说明 |
|------|------|
| `bind_tools(tools)` | 绑定工具，响应可含 `tool_calls` |
| `with_structured_output(schema)` | 结构化输出（Pydantic / JSON Schema） |
| `with_retry(...)` | 失败重试 |
| `with_fallbacks([model2])` | 降级备用模型 |
| `configurable_fields(...)` | 运行时切换 model 参数 |
| `configurable_alternatives(...)` | 运行时切换整个模型 |

### bind_tools

```python
llm_with_tools = llm.bind_tools([search_tool, calculator_tool])
response = llm_with_tools.invoke("What's 25 * 4?")
print(response.tool_calls)
```

### with_structured_output

```python
from pydantic import BaseModel, Field

class Answer(BaseModel):
    answer: str = Field(description="The answer")
    confidence: float = Field(description="Confidence 0-1")

structured_llm = llm.with_structured_output(Answer)
result = structured_llm.invoke("What is 2+2?")
# → Answer(answer="4", confidence=1.0)
```

> 现代模型优先用 `with_structured_output`；旧模型或需额外校验时用 Output Parser。

---

## 7. Model Profile

`ModelProfile` 描述模型能力（context window、是否支持 vision/tools 等），供框架自动推断行为。

Partner 包在 `data/` 目录维护 profile 数据，通过 `langchain-profiles` CLI 生成。

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")
print(llm.profile)  # 能力 flags
```

---

## 8. 与 LCEL 集成

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

chain = (
    ChatPromptTemplate.from_template("Summarize: {text}")
    | ChatOpenAI(model="gpt-4o")
    | StrOutputParser()
)

chain.invoke({"text": "Long article..."})
```

---

## 9. 实战示例

### 多轮对话

```python
messages = [
    SystemMessage("You are a Python tutor."),
    HumanMessage("What is a decorator?"),
]
response = llm.invoke(messages)
messages.append(response)
messages.append(HumanMessage("Show an example."))
response2 = llm.invoke(messages)
```

### 结构化提取

```python
from pydantic import BaseModel

class Person(BaseModel):
    name: str
    age: int

structured = llm.with_structured_output(Person)
person = structured.invoke("John is 30 years old")
```

### 带降级的生产调用

```python
primary = ChatOpenAI(model="gpt-4o", timeout=10)
fallback = ChatOpenAI(model="gpt-4o-mini", timeout=30)

robust_llm = primary.with_fallbacks([fallback]).with_retry(stop_after_attempt=3)
```

---

## 10. 最佳实践

- **优先 Chat Model**，避免 legacy `BaseLLM`
- **结构化输出优先** `with_structured_output`，而非手写 JSON 解析
- **工具调用** 用 `bind_tools` + Agent，而非 prompt 里描述 JSON
- **流式 UI** 用 `stream` / `astream_events`
- **生产环境** 加 `with_retry`、`with_fallbacks`、rate limiter
- **Tracing** 通过 `config["callbacks"]` 或 LangSmith 环境变量

---

## 参考

- 源码：`libs/core/langchain_core/language_models/`
- 相关：`Prompt.md`、`Messages.md`、`Tools.md`、`OutputParser.md`
