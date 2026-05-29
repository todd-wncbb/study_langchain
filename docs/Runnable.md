# LangChain Runnable 详解

> 本文档介绍 LangChain 核心抽象 `Runnable` 的设计思想、API 用法与常见组合模式。
> 源码位于 `langchain-core` 包的 `langchain_core.runnables` 模块。

---

## 目录

- [1. 什么是 Runnable](#1-什么是-runnable)
- [2. 核心 API](#2-核心-api)
- [3. LCEL 组合：顺序与并行](#3-lcel-组合顺序与并行)
- [4. RunnableConfig 执行配置](#4-runnableconfig-执行配置)
- [5. 常用 Runnable 类型](#5-常用-runnable-类型)
- [6. 增强方法（with_*）](#6-增强方法with_)
- [7. Schema 与类型推断](#7-schema-与类型推断)
- [8. 调试与可观测性](#8-调试与可观测性)
- [9. 完整实战示例](#9-完整实战示例)
- [10. 类型体系总览](#10-类型体系总览)
- [11. 最佳实践](#11-最佳实践)

---

## 1. 什么是 Runnable

`Runnable` 是 LangChain 中**最小的工作单元抽象**，表示一段可执行的逻辑：接收输入、产生输出。

```python
Input → Runnable → Output
```

LangChain 里几乎所有重要组件都实现了 `Runnable` 接口，例如：

| 组件 | 说明 |
|------|------|
| `ChatOpenAI` / 各类 LLM | 语言模型 |
| `ChatPromptTemplate` | 提示词模板 |
| `StrOutputParser` | 输出解析器 |
| `BaseRetriever` | 检索器 |
| 自定义函数 | 通过 `RunnableLambda` 包装 |

**LangChain Expression Language（LCEL）** 就是基于 `Runnable` 的声明式组合语法。用 `|` 和 `{}` 把多个组件串成链，组合后的链**自动继承**同步、异步、批量、流式等全部调用能力。

### 设计目标

1. **统一接口** — 不管底层是 LLM、检索器还是普通函数，调用方式一致
2. **声明式组合** — 用管道符 `|` 和字典 `{}` 构建复杂链路，无需手写控制流
3. **能力自动传播** — 组合链自动支持 `invoke` / `batch` / `stream` / `ainvoke`
4. **可观测性** — 通过 `config` 传递 callbacks，接入 LangSmith 等 tracing 工具

---

## 2. 核心 API

每个 `Runnable` 都提供以下标准方法：

| 方法 | 类型 | 说明 |
|------|------|------|
| `invoke(input, config=None)` | 同步 | 单次调用，输入 → 输出 |
| `ainvoke(input, config=None)` | 异步 | 异步单次调用 |
| `batch(inputs, config=None)` | 同步 | 批量处理，默认线程池并行 |
| `abatch(inputs, config=None)` | 异步 | 异步批量处理 |
| `stream(input, config=None)` | 同步 | 流式输出（逐块返回） |
| `astream(input, config=None)` | 异步 | 异步流式输出 |
| `batch_as_completed(inputs)` | 同步 | 批量处理，完成一个返回一个 |
| `astream_events(input, config=None)` | 异步 | 流式返回中间事件（调试用） |

### 2.1 invoke — 最基础的调用

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")
result = llm.invoke("Hello, world!")
print(result.content)
```

### 2.2 batch — 批量并行处理

默认使用线程池并行调用 `invoke`，适合 IO 密集型任务（如多次 LLM 请求）：

```python
results = llm.batch(["问题1", "问题2", "问题3"])
# 返回 list[AIMessage]，三个请求并行执行
```

可通过 `config` 中的 `max_concurrency` 控制最大并发数。

### 2.3 stream — 流式输出

对于支持流式的组件（如 ChatModel），逐块返回结果，适合实时 UI 展示：

```python
for chunk in llm.stream("讲个笑话"):
    print(chunk.content, end="", flush=True)
```

### 2.4 同步 vs 异步

- 带 `a` 前缀的方法（`ainvoke`、`astream` 等）是异步版本
- 默认实现中，异步方法通过 `asyncio` 线程池调用同步版本
- 子类（如 `ChatOpenAI`）可 override 为原生 async，性能更好

```python
# 异步调用
result = await llm.ainvoke("Hello")

# 异步流式
async for chunk in llm.astream("Hello"):
    print(chunk.content, end="")
```

---

## 3. LCEL 组合：顺序与并行

LCEL 提供两种核心组合原语：

### 3.1 RunnableSequence — 顺序执行（`|` 运算符）

用管道符 `|` 把多个 Runnable 串联，前一个的输出作为后一个的输入：

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

chain = (
    ChatPromptTemplate.from_template("Tell me a joke about {topic}")
    | ChatOpenAI(model="gpt-4o")
    | StrOutputParser()
)

chain.invoke({"topic": "programming"})
# → "Why do programmers prefer dark mode? ..."
```

数据流：

```
{"topic": "programming"}
        ↓  ChatPromptTemplate
  [HumanMessage("Tell me a joke about programming")]
        ↓  ChatOpenAI
  AIMessage(content="Why do programmers...")
        ↓  StrOutputParser
  "Why do programmers..."
```

以下写法完全等价：

```python
# 方式 1：管道符
chain = prompt | llm | parser

# 方式 2：pipe 方法
chain = prompt.pipe(llm).pipe(parser)

# 方式 3：显式构造
from langchain_core.runnables import RunnableSequence
chain = RunnableSequence(first=prompt, middle=[llm], last=parser)
```

### 3.2 RunnableParallel — 并行执行（`{}` 字典）

在链中使用 `{}` 字典，LangChain 会自动将其转换为 `RunnableParallel`。**所有分支接收相同的输入，并行执行，结果合并为字典**：

```python
from langchain_core.runnables import RunnableLambda

add_one = RunnableLambda(lambda x: x + 1)
mul_two = RunnableLambda(lambda x: x * 2)
mul_five = RunnableLambda(lambda x: x * 5)

# 先顺序 +1，再并行 *2 和 *5
chain = add_one | {
    "mul_2": mul_two,
    "mul_5": mul_five,
}

chain.invoke(1)
# → {"mul_2": 4, "mul_5": 10}
```

以下写法等价：

```python
from langchain_core.runnables import RunnableParallel

chain = add_one | RunnableParallel(mul_2=mul_two, mul_5=mul_five)
```

数据流：

```
输入 1
  ↓ add_one（顺序）
  2 ──────────────┬── mul_two  → 4  ─┐
                  └── mul_five → 10 ─┤→ {"mul_2": 4, "mul_5": 10}
                                     （并行）
```

### 3.3 顺序 + 并行混用

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

model = ChatOpenAI(model="gpt-4o")

joke_chain = ChatPromptTemplate.from_template("讲个关于 {topic} 的笑话") | model | StrOutputParser()
poem_chain = ChatPromptTemplate.from_template("写一首关于 {topic} 的诗") | model | StrOutputParser()

# 同一个 topic，并行生成笑话和诗
chain = {
    "joke": joke_chain,
    "poem": poem_chain,
}

result = chain.invoke({"topic": "编程"})
# → {"joke": "...", "poem": "..."}
```

### 3.4 普通函数自动包装

`|` 右侧可以是普通函数或字典，内部会通过 `coerce_to_runnable` 自动转换：

| 传入类型 | 转换为 |
|----------|--------|
| `Runnable` | 原样返回 |
| `callable` | `RunnableLambda` |
| `dict` | `RunnableParallel` |
| `generator function` | `RunnableGenerator` |

---

## 4. RunnableConfig 执行配置

每次调用都可传入 `config: RunnableConfig`，用于控制执行行为、传递 tracing 信息：

```python
chain.invoke(
    input,
    config={
        "tags": ["production", "v2"],
        "metadata": {"user_id": "123", "session": "abc"},
        "callbacks": [my_callback_handler],
        "max_concurrency": 5,
        "recursion_limit": 25,
        "run_name": "my_chain",
        "configurable": {"session_id": "user-42"},
    },
)
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `tags` | `list[str]` | 标签，用于过滤和 tracing |
| `metadata` | `dict[str, Any]` | 元数据，传给 callback 的 start 事件 |
| `callbacks` | `Callbacks` | 回调处理器列表 |
| `run_name` | `str` | 本次运行的名称（tracing 用） |
| `max_concurrency` | `int` | 批量调用时的最大并发数 |
| `recursion_limit` | `int` | 最大递归深度，默认 25 |
| `configurable` | `dict[str, Any]` | 运行时动态配置（见下文） |
| `run_id` | `UUID` | 唯一运行 ID |

**Config 自动传播**：子 Runnable 会自动继承父级 config（通过 `ContextVar`），无需手动逐层传递。子级 config 会与父级 merge，而非覆盖。

### 4.1 预绑定 Config — with_config

```python
production_chain = chain.with_config(
    tags=["production"],
    metadata={"env": "prod"},
)

production_chain.invoke(input)  # 自动携带上述 config
```

---

## 5. 常用 Runnable 类型

### 5.1 RunnableLambda — 包装普通函数

```python
from langchain_core.runnables import RunnableLambda

def uppercase(text: str) -> str:
    return text.upper()

runnable = RunnableLambda(uppercase)
runnable.invoke("hello")  # "HELLO"

# 可直接用于组合
chain = llm | RunnableLambda(lambda msg: msg.content) | RunnableLambda(uppercase)
```

也支持 async 函数和接受 `RunnableConfig` 的函数：

```python
async def async_fn(x: str) -> str:
    return x.upper()

def fn_with_config(x: str, config: RunnableConfig) -> str:
    tags = config.get("tags", [])
    return f"[{tags}] {x.upper()}"
```

### 5.2 RunnablePassthrough — 透传输入

几乎等同恒等函数，但在并行链中常用于「保留原始值」：

```python
from langchain_core.runnables import RunnablePassthrough

chain = llm | {
    "original": RunnablePassthrough(),   # 保留 LLM 原始输出
    "parsed": StrOutputParser(),       # 解析后的文本
}

result = chain.invoke("hello")
# → {"original": AIMessage(...), "parsed": "..."}
```

### 5.3 RunnablePassthrough.assign — 追加字段

在保留原有 dict 的基础上，追加新 key：

```python
from langchain_core.runnables import RunnablePassthrough

chain = {
    "llm1": joke_chain,
    "llm2": poem_chain,
} | RunnablePassthrough.assign(
    total_len=lambda x: len(x["llm1"]) + len(x["llm2"])
)

result = chain.invoke({"topic": "猫"})
# → {"llm1": "...", "llm2": "...", "total_len": 42}
```

### 5.4 RunnableBranch — 条件分支

根据条件选择不同分支执行：

```python
from langchain_core.runnables import RunnableBranch

branch = RunnableBranch(
    (lambda x: x["language"] == "en", english_chain),
    (lambda x: x["language"] == "zh", chinese_chain),
    default_chain,  # 最后一个参数是 default 分支
)

branch.invoke({"language": "zh", "query": "你好"})
```

### 5.5 RunnableWithMessageHistory — 对话历史

为任意 Runnable 自动管理 chat message history：

```python
from langchain_core.runnables.history import RunnableWithMessageHistory

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,  # (session_id) -> BaseChatMessageHistory
    input_messages_key="question",
    history_messages_key="history",
)

chain_with_history.invoke(
    {"question": "你好"},
    config={"configurable": {"session_id": "user-123"}},
)
```

### 5.6 RunnablePick — 提取 dict 字段

```python
from langchain_core.runnables import RunnablePick

chain = parallel_chain | RunnablePick("joke")  # 只取 "joke" 字段
```

---

## 6. 增强方法（with_*）

所有 `Runnable`（包括组合链）都支持以下增强方法，采用**装饰器模式**，返回新的 Runnable 而不修改原对象：

### 6.1 with_retry — 失败重试

```python
chain = (
    prompt | llm | parser
).with_retry(
    stop_after_attempt=3,
    retry_if_exception_type=(TimeoutError, RateLimitError),
    wait_exponential_jitter=True,
)

chain.invoke(input)  # 失败时最多重试 3 次，指数退避
```

### 6.2 with_fallbacks — 降级备用

主 Runnable 失败时，依次尝试 fallback 列表：

```python
primary = ChatOpenAI(model="gpt-4o")
fallback = ChatOpenAI(model="gpt-4o-mini")

chain = primary.with_fallbacks([fallback])

chain.invoke("Hello")  # gpt-4o 失败时自动切换到 gpt-4o-mini
```

### 6.3 with_config — 绑定配置

```python
tagged_chain = chain.with_config(tags=["experiment-v3"])
tagged_chain.invoke(input)
```

### 6.4 with_listeners — 生命周期监听

```python
chain = chain.with_listeners(
    on_start=lambda run: print(f"开始: {run.name}"),
    on_end=lambda run: print(f"结束: {run.name}, 耗时: {run.end_time - run.start_time}"),
    on_error=lambda run: print(f"错误: {run.error}"),
)
```

### 6.5 configurable_fields / configurable_alternatives — 运行时切换

把 Runnable 的字段暴露为运行时配置，无需重建对象：

```python
from langchain_core.runnables import ConfigurableField

model = ChatOpenAI(model="gpt-4o").configurable_fields(
    model_name=ConfigurableField(
        id="model",
        name="LLM Model",
        description="The LLM model to use",
    )
)

# 运行时切换模型
model.invoke("Hello", config={"configurable": {"model": "gpt-4o-mini"}})
```

`configurable_alternatives` 则允许在运行时切换整个 Runnable 实例（如切换不同 provider 的 LLM）。

### 6.6 map — 对列表逐元素应用

```python
from langchain_core.runnables import RunnableLambda

double = RunnableLambda(lambda x: x * 2)
double.map().invoke([1, 2, 3])  # [2, 4, 6]
```

---

## 7. Schema 与类型推断

Runnable 可通过 `input_schema` 和 `output_schema` 属性获取 Pydantic 模型，描述输入输出结构：

```python
chain = prompt | llm | StrOutputParser()

print(chain.input_schema.model_json_schema())
# → {"type": "object", "properties": {"topic": {"type": "string"}}, ...}

print(chain.output_schema.model_json_schema())
# → {"type": "string", ...}
```

这在以下场景很有用：

- 自动生成 API 文档
- 构建 UI 表单
- 与 structured output 集成
- LangServe 部署时自动生成 OpenAPI spec

---

## 8. 调试与可观测性

### 8.1 全局 Debug 模式

```python
from langchain_core.globals import set_debug

set_debug(True)
chain.invoke(input)  # 打印详细的中间步骤
```

### 8.2 Callbacks

```python
from langchain_core.tracers import ConsoleCallbackHandler

chain.invoke(input, config={"callbacks": [ConsoleCallbackHandler()]})
```

### 8.3 stream_events — 流式中间事件

```python
async for event in chain.astream_events(input, version="v2"):
    if event["event"] == "on_chat_model_stream":
        print(event["data"]["chunk"].content, end="")
```

### 8.4 LangSmith

传入 LangSmith 的 tracer 或直接设置环境变量，即可在 LangSmith 平台查看完整 trace：

```python
import os
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "your-key"

chain.invoke(input)  # 自动上报到 LangSmith
```

---

## 9. 完整实战示例

### 9.1 基础 RAG 链

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS

# 组件
retriever = FAISS.from_texts(["LangChain is a framework..."], OpenAIEmbeddings()).as_retriever()
llm = ChatOpenAI(model="gpt-4o")

prompt = ChatPromptTemplate.from_template("""
根据以下上下文回答问题：

{context}

问题：{question}
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 组合
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("What is LangChain?")
```

数据流：

```
" What is LangChain? "
        ↓ RunnableParallel
  ┌─ retriever → format_docs → context: "LangChain is..."
  └─ Passthrough ──────────── → question: "What is LangChain?"
        ↓ prompt
  [HumanMessage("根据以下上下文...")]
        ↓ llm → parser
  "LangChain is a framework for..."
```

### 9.2 带重试和降级的生产链

```python
from langchain_openai import ChatOpenAI

primary = ChatOpenAI(model="gpt-4o", timeout=10)
fallback = ChatOpenAI(model="gpt-4o-mini", timeout=30)

chain = (
    prompt
    | primary.with_fallbacks([fallback])
    | StrOutputParser()
).with_retry(stop_after_attempt=3)

result = chain.invoke({"topic": "AI"})
```

### 9.3 并行多任务

```python
from langchain_core.runnables import RunnableParallel

analysis_chain = RunnableParallel(
    summary=summary_prompt | llm | StrOutputParser(),
    sentiment=sentiment_prompt | llm | StrOutputParser(),
    keywords=keyword_prompt | llm | StrOutputParser(),
)

result = analysis_chain.invoke({"text": "今天天气真好，心情很愉快。"})
# → {"summary": "...", "sentiment": "positive", "keywords": "天气, 心情"}
```

---

## 10. 类型体系总览

```
Runnable                              # 抽象基类，定义 invoke/batch/stream 等接口
├── RunnableSerializable              # 可序列化（支持 JSON/YAML 持久化）
│   ├── RunnableSequence              # 顺序链：A | B | C
│   ├── RunnableParallel              # 并行链：{key: runnable, ...}
│   ├── RunnableLambda                # 包装普通 callable
│   ├── RunnableBranch                # 条件分支
│   ├── RunnablePassthrough           # 透传 / assign
│   ├── RunnablePick                  # 提取 dict 字段
│   ├── RunnableEach                  # 对列表逐元素 map
│   └── RunnableWithFallbacks         # 降级备用
├── RunnableBinding                   # 绑定 config / kwargs
├── RunnableGenerator                 # 包装 generator 函数
├── RunnableRetry                     # 重试（via with_retry）
├── RunnableWithMessageHistory        # 对话历史管理
└── BaseLanguageModel                 # LLM 基类
    ├── BaseChatModel                 # ChatOpenAI, ChatAnthropic 等
    └── BaseLLM                       # 文本补全模型
```

---

## 11. 最佳实践

### 优先使用 LCEL 组合

```python
# ✅ 推荐：声明式，自动继承 batch/stream/async
chain = prompt | llm | parser

# ❌ 避免：命令式手写
def chain(input):
    messages = prompt.invoke(input)
    response = llm.invoke(messages)
    return parser.invoke(response)
```

### 用 RunnablePassthrough 保留中间值

在并行链中需要同时保留原始值和处理结果时：

```python
chain = step | {
    "raw": RunnablePassthrough(),
    "processed": process_step,
}
```

### 用 with_config 分离环境配置

```python
dev_chain = chain.with_config(tags=["dev"])
prod_chain = chain.with_config(tags=["prod"], metadata={"env": "production"})
```

### 生产环境加重试和降级

```python
robust_chain = (
    primary_llm.with_fallbacks([fallback_llm])
    .with_retry(stop_after_attempt=3)
)
```

### 利用 input_schema 做输入校验

```python
schema = chain.input_schema.model_json_schema()
# 可用于 API 参数校验、前端表单生成等
```

---

## 参考

- 源码：`libs/core/langchain_core/runnables/`
- 官方文档：[LangChain Expression Language (LCEL)](https://docs.langchain.com/oss/python/langchain/lcel)
- Runnable API 参考：[langchain-core runnables](https://python.langchain.com/api_reference/core/runnables.html)
