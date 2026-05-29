# LangChain Tools 详解

> 本文档介绍 LangChain 中 Tools（工具）的设计思想、核心类型与常见用法。
> 源码位于 `langchain-core` 的 `langchain_core.tools` 模块，Agent 集成见 `langchain` 包的 `create_agent`。

---

## 目录

- [1. 什么是 Tools](#1-什么是-tools)
- [2. 核心概念](#2-核心概念)
- [3. @tool 装饰器 — 最常用方式](#3-tool-装饰器--最常用方式)
- [4. StructuredTool 与 Tool](#4-structuredtool-与-tool)
- [5. 工具 Schema 与描述](#5-工具-schema-与描述)
- [6. 调用工具](#6-调用工具)
- [7. 与 LLM 集成：bind_tools](#7-与-llm-集成bind_tools)
- [8. 与 Agent 集成：create_agent](#8-与-agent-集成create_agent)
- [9. 注入参数（Injected Args）](#9-注入参数injected-args)
- [10. 错误处理](#10-错误处理)
- [11. 内置与常用工具模式](#11-内置与常用工具模式)
- [12. Runnable 转 Tool](#12-runnable-转-tool)
- [13. 完整实战示例](#13-完整实战示例)
- [14. 类型体系总览](#14-类型体系总览)
- [15. 最佳实践](#15-最佳实践)

---

## 1. 什么是 Tools

在 LangChain 中，**Tool（工具）** 是 Agent 或 LLM 与外部世界交互的接口。模型根据工具的名称和描述，决定是否调用以及传什么参数。

```
用户问题 → LLM（选择工具 + 生成参数）→ Tool 执行 → ToolMessage 返回结果 → LLM 生成最终回答
```

Tool 解决的核心问题：

| 问题 | Tool 的解决方案 |
|------|----------------|
| LLM 无法访问实时数据 | 提供 search、weather 等 API 工具 |
| LLM 无法执行计算 | 提供 calculator、code interpreter |
| LLM 无法操作数据库 | 提供 SQL、retriever 工具 |
| LLM 知识有截止日期 | 通过工具查询最新信息 |

**Tool 是 Runnable**：继承 `RunnableSerializable[str | dict | ToolCall, Any]`，支持 `invoke` / `ainvoke`，可参与 LCEL 链。

---

## 2. 核心概念

### 2.1 BaseTool

所有工具的基类：

```python
class BaseTool(RunnableSerializable[str | dict | ToolCall, Any]):
    name: str              # 工具唯一名称，LLM 靠它选择工具
    description: str       # 工具描述，LLM 靠它理解何时/如何使用
    args_schema: ArgsSchema  # 输入参数的 Pydantic 模型或 JSON Schema
    return_direct: bool    # True 时 Agent 直接返回工具结果，不再循环
    handle_tool_error: ... # 工具出错时的处理方式
    response_format: Literal["content", "content_and_artifact"]
    extras: dict           # Provider 特定配置（如 Anthropic cache_control）
```

### 2.2 工具调用的完整生命周期

```
1. 定义 Tool（name + description + args_schema）
        ↓
2. llm.bind_tools([tool]) 或 create_agent(model, tools=[tool])
        ↓
3. LLM 返回 AIMessage(tool_calls=[{name, args, id}])
        ↓
4. 执行 tool.invoke(tool_call) 或 Agent 自动执行
        ↓
5. 得到 ToolMessage(content=结果, tool_call_id=id)
        ↓
6. 将 ToolMessage 追加到 messages，再次调用 LLM
        ↓
7. LLM 返回最终 AIMessage（文本回答）
```

### 2.3 Tool 输入的三种形式

`invoke` 接受三种输入：

```python
# 1. 字符串（单参数工具）
tool.invoke("hello")

# 2. 字典（多参数工具）
tool.invoke({"city": "北京", "unit": "celsius"})

# 3. ToolCall（来自 AIMessage，Agent 场景）
tool.invoke({"name": "get_weather", "args": {"city": "北京"}, "id": "call_abc"})
```

---

## 3. @tool 装饰器 — 最常用方式

`@tool` 是把普通 Python 函数转为 Tool 的推荐方式，自动推断 schema：

```python
from langchain_core.tools import tool

@tool
def search(query: str) -> str:
    """Search the web for information.

    Use this when you need current information or facts you don't know.
    """
    return f"Results for: {query}"
```

函数要求：
- 有 **type hints**（用于推断 args_schema）
- 有 **docstring**（作为 description 传给 LLM）

### 3.1 装饰器变体

```python
# 自定义名称
@tool("web_search")
def search(query: str) -> str:
    """Search the web."""
    ...

# 带参数的装饰器
@tool(parse_docstring=True)
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get weather for a city.

    Args:
        city: The city name.
        unit: Temperature unit, celsius or fahrenheit.
    """
    ...

# 直接返回，跳过后续 Agent 循环
@tool(return_direct=True)
def get_final_answer() -> str:
    """Return the final answer directly."""
    return "42"

# content + artifact 双输出
@tool(response_format="content_and_artifact")
def search_with_docs(query: str) -> tuple[str, list]:
    """Search and return both summary and raw documents."""
    docs = retriever.invoke(query)
    summary = format_docs(docs)
    return summary, docs  # (content, artifact)
```

### 3.2 异步工具

```python
@tool
async def async_search(query: str) -> str:
    """Async search."""
    result = await fetch_from_api(query)
    return result
```

`@tool` 会自动识别 `async def`，注册 sync 和 async 两套实现。

### 3.3 自定义 args_schema

```python
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="The search query")
    max_results: int = Field(default=5, description="Max number of results")

@tool(args_schema=SearchInput)
def search(query: str, max_results: int = 5) -> str:
    """Search the web."""
    ...
```

---

## 4. StructuredTool 与 Tool

### 4.1 StructuredTool — 多参数工具（默认）

`@tool` 在 `infer_schema=True`（默认）时创建 `StructuredTool`，支持任意数量、类型的参数：

```python
from langchain_core.tools import StructuredTool

def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

tool = StructuredTool.from_function(
    multiply,
    name="multiply",
    description="Multiply two integers.",
)

tool.invoke({"a": 3, "b": 4})  # 12
tool.run({"a": 3, "b": 4})       # 同上
```

### 4.2 Tool — 单字符串输入（旧版）

`Tool` 只接受单个字符串输入，适用于简单场景：

```python
from langchain_core.tools import Tool

tool = Tool(
    name="search",
    func=lambda query: f"Results: {query}",
    description="Search the web for a query string.",
)

tool.invoke("LangChain")  # 只能传字符串
```

新代码优先用 `@tool` / `StructuredTool`，除非明确只需单字符串输入。

### 4.3 对比

| 特性 | StructuredTool | Tool |
|------|---------------|------|
| 输入 | `dict`（多参数） | `str`（单参数） |
| Schema 推断 | 自动（from function signature） | 无 / 可选 |
| 推荐程度 | ✅ 默认 | legacy |

---

## 5. 工具 Schema 与描述

LLM 通过 **name + description + args schema** 决定如何调用工具。

### 5.1 查看工具 Schema

```python
@tool
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get current weather for a city."""
    ...

# JSON Schema（发给 LLM 的格式）
print(get_weather.tool_call_schema.model_json_schema())
# → {
#     "title": "get_weather",
#     "description": "Get current weather for a city.",
#     "type": "object",
#     "properties": {
#         "city": {"title": "City", "type": "string"},
#         "unit": {"title": "Unit", "type": "string", "default": "celsius"}
#     },
#     "required": ["city"]
#   }

# 参数属性
print(get_weather.args)
# → {"city": {"type": "string", ...}, "unit": {...}}
```

### 5.2 Description 优先级

1. `@tool(description="...")` 显式指定
2. 函数 docstring
3. `args_schema` 的 description

**Description 质量直接影响工具调用准确率**，应说明：
- 工具做什么
- 什么时候该用 / 不该用
- 参数含义和格式要求

```python
@tool
def search_arxiv(query: str) -> str:
    """Search arXiv for academic papers.

    Use this tool when the user asks about research papers, scientific
    publications, or academic topics. Do NOT use for general web search.

    Args:
        query: Search terms, e.g. "transformer architecture attention"
    """
    ...
```

### 5.3 parse_docstring — 从 docstring 解析参数描述

```python
@tool(parse_docstring=True)
def calculate(bmi: float, height: float, weight: float) -> str:
    """Calculate BMI.

    Args:
        bmi: Body mass index value.
        height: Height in meters.
        weight: Weight in kilograms.
    """
    ...
```

参数描述会写入 JSON Schema 的 `properties.*.description`，帮助 LLM 正确填参。

### 5.4 渲染工具列表（文本格式）

用于 ReAct 等需要把工具描述写入 Prompt 的场景：

```python
from langchain_core.tools import render_text_description, render_text_description_and_args

tools = [search_tool, calculator_tool]

# 名称 + 描述
print(render_text_description(tools))
# search(query: str) - Search the web.
# calculator(expression: str) - Evaluate math expressions.

# 名称 + 描述 + 参数 schema
print(render_text_description_and_args(tools))
```

---

## 6. 调用工具

### 6.1 invoke / run

```python
# Runnable 方式
result = search_tool.invoke({"query": "LangChain tutorial"})

# 传统 run 方式（等价）
result = search_tool.run({"query": "LangChain tutorial"})

# 传入完整 ToolCall
result = search_tool.invoke({
    "name": "search",
    "args": {"query": "LangChain"},
    "id": "call_123",
    "type": "tool_call",
})
```

### 6.2 异步调用

```python
result = await search_tool.ainvoke({"query": "async search"})
# 或
result = await search_tool.arun({"query": "async search"})
```

### 6.3 手动执行 Tool Call 循环

不依赖 Agent，手动处理 tool_calls：

```python
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools([get_weather])

messages = [HumanMessage("北京今天天气怎么样？")]
ai_msg = llm_with_tools.invoke(messages)

if ai_msg.tool_calls:
    messages.append(ai_msg)
    for tc in ai_msg.tool_calls:
        # 找到对应工具并执行
        tool_result = get_weather.invoke(tc)
        messages.append(ToolMessage(
            content=str(tool_result),
            tool_call_id=tc["id"],
        ))
    final = llm_with_tools.invoke(messages)
    print(final.content)
```

---

## 7. 与 LLM 集成：bind_tools

`bind_tools` 将工具绑定到 Chat 模型，模型可在响应中返回 `tool_calls`：

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools([search_tool, calculator_tool])

response = llm_with_tools.invoke("What's 25 * 4?")
print(response.tool_calls)
# → [{'name': 'calculator', 'args': {'expression': '25 * 4'}, 'id': 'call_...'}]
```

`bind_tools` 接受的工具形式：
- `BaseTool` 实例
- `@tool` 装饰的函数
- Pydantic 模型（作为 schema）
- OpenAI function dict 格式

```python
# 强制使用特定工具
llm.bind_tools([search_tool], tool_choice="search")

# 强制使用任意工具
llm.bind_tools([search_tool, calculator_tool], tool_choice="any")
```

绑定后返回的是新的 `Runnable`，原 LLM 对象不变。

---

## 8. 与 Agent 集成：create_agent

`create_agent`（LangChain 1.x）自动处理 tool call 循环：

```python
from langchain.agents import create_agent
from langchain_core.tools import tool

@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Results for: {query}"

@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"{city}: Sunny, 25°C"

agent = create_agent(
    model="openai:gpt-4o",
    tools=[search, get_weather],
    system_prompt="You are a helpful assistant.",
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "北京天气怎么样？"}]
})
print(result["messages"][-1].content)
```

Agent 内部流程：

```
model 节点 → 有 tool_calls? → tools 节点（并行执行）→ 回到 model 节点 → 无 tool_calls → 结束
```

支持：
- 多工具并行调用
- 多轮 tool call 循环
- Checkpointer 持久化状态
- Middleware 拦截和修改行为

---

## 9. 注入参数（Injected Args）

某些参数不应暴露给 LLM，而是在运行时由框架注入。

### 9.1 InjectedToolCallId

自动注入当前 tool call 的 ID，便于返回 `ToolMessage`：

```python
from typing import Annotated
from langchain_core.tools import tool, InjectedToolCallId
from langchain_core.messages import ToolMessage

@tool
def my_tool(x: int, tool_call_id: Annotated[str, InjectedToolCallId]) -> ToolMessage:
    """Process x and return a ToolMessage."""
    return ToolMessage(
        content=str(x * 2),
        artifact={"raw": x},
        tool_call_id=tool_call_id,
    )
```

`tool_call_id` **不会**出现在发给 LLM 的 schema 中。

### 9.2 ToolRuntime（create_agent / LangGraph）

在 Agent 中，工具可注入 `ToolRuntime`，访问运行时上下文：

```python
from langchain.tools import ToolRuntime
from langchain_core.tools import tool

@tool
def my_tool(x: int, runtime: ToolRuntime) -> str:
    """Tool with runtime access."""
    state = runtime.state          # 当前 Agent 状态
    config = runtime.config        # RunnableConfig
    store = runtime.store          # 持久化存储
    tool_call_id = runtime.tool_call_id
    return f"Processed {x}, state keys: {list(state.keys())}"
```

`ToolRuntime` 同样不会暴露给 LLM。

### 9.3 InjectedState / InjectedStore

LangGraph Agent 还支持注入状态和存储：

```python
from typing import Annotated
from langchain.tools import InjectedState, InjectedStore

@tool
def update_preference(
    key: str,
    value: str,
    state: Annotated[dict, InjectedState],
    store: Annotated[Any, InjectedStore],
) -> str:
    """Update user preference in state and store."""
    ...
```

---

## 10. 错误处理

### 10.1 ToolException

工具内部抛出 `ToolException`，可被 Agent 捕获并作为 observation 返回，而不是中断整个流程：

```python
from langchain_core.tools import tool, ToolException

@tool
def divide(a: float, b: float) -> float:
    """Divide a by b."""
    if b == 0:
        raise ToolException("Division by zero is not allowed.")
    return a / b
```

### 10.2 handle_tool_error

控制 `ToolException` 的处理方式：

```python
@tool(handle_tool_error=True)  # 返回错误字符串给 LLM
def risky_tool(x: str) -> str:
    ...

@tool(handle_tool_error="Custom error message for the model")
def risky_tool(x: str) -> str:
    ...

@tool(handle_tool_error=lambda e: f"Failed: {e}")
def risky_tool(x: str) -> str:
    ...
```

### 10.3 handle_validation_error

参数校验失败（Pydantic ValidationError）的处理：

```python
@tool(handle_validation_error=True)
def typed_tool(count: int) -> str:
    """Tool that requires an integer."""
    return str(count)
```

---

## 11. 内置与常用工具模式

### 11.1 create_retriever_tool — 检索工具

把 Retriever 包装为 Tool，用于 RAG Agent：

```python
from langchain_core.tools import create_retriever_tool

retriever_tool = create_retriever_tool(
    retriever,
    name="search_documents",
    description="Search company internal documents for relevant information.",
)

agent = create_agent(model="openai:gpt-4o", tools=[retriever_tool])
```

内部逻辑：`retriever.invoke(query)` → 格式化 Document → 返回字符串。

### 11.2 BaseToolkit — 工具集合

相关工具组织为 Toolkit：

```python
from langchain_core.tools import BaseToolkit

class MyToolkit(BaseToolkit):
    def get_tools(self) -> list[BaseTool]:
        return [self.search_tool, self.calculator_tool]

toolkit = MyToolkit()
agent = create_agent(model="openai:gpt-4o", tools=toolkit.get_tools())
```

社区集成包（如 `langchain-community`）提供大量预置 Toolkit（SQL、GitHub、Slack 等）。

### 11.3 response_format: content_and_artifact

工具返回两部分：给模型看的 content + 代码侧保留的 artifact：

```python
@tool(response_format="content_and_artifact")
def search_docs(query: str) -> tuple[str, list]:
    docs = retriever.invoke(query)
    content = "\n\n".join(d.page_content for d in docs)
    return content, docs  # LLM 看 content，后续节点可用 artifact
```

Agent 会将 artifact 存入 `ToolMessage.artifact`，不发给 LLM。

### 11.4 Provider 特定 extras

```python
@tool(extras={"defer_loading": True, "cache_control": {"type": "ephemeral"}})
def my_tool(x: str) -> str:
    """Tool with Anthropic-specific config."""
    return x
```

---

## 12. Runnable 转 Tool

任意 `Runnable` 可转为 Tool：

```python
from langchain_core.tools import convert_runnable_to_tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

chain = ChatPromptTemplate.from_template("Summarize: {text}") | ChatOpenAI() | StrOutputParser()

summary_tool = convert_runnable_to_tool(
    chain,
    name="summarize",
    description="Summarize the given text.",
)

agent = create_agent(model="openai:gpt-4o", tools=[summary_tool])
```

也可直接用 `@tool` 包装 Runnable：

```python
summary_tool = tool("summarize", chain, description="Summarize text.")
```

---

## 13. 完整实战示例

### 13.1 基础 Agent + 多工具

```python
from langchain.agents import create_agent
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

agent = create_agent(
    model="openai:gpt-4o",
    tools=[add, multiply],
    system_prompt="You are a math assistant. Use tools for calculations.",
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "What is (3 + 5) * 2?"}]
})
print(result["messages"][-1].content)
```

### 13.2 手动 Tool Call 循环

```python
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

@tool
def get_stock_price(symbol: str) -> str:
    """Get the current stock price for a symbol."""
    prices = {"AAPL": "$175", "GOOG": "$140"}
    return prices.get(symbol, "Unknown symbol")

llm = ChatOpenAI(model="gpt-4o").bind_tools([get_stock_price])
tools_map = {"get_stock_price": get_stock_price}

messages = [HumanMessage("What's the price of AAPL?")]

while True:
    ai_msg = llm.invoke(messages)
    messages.append(ai_msg)

    if not ai_msg.tool_calls:
        break

    for tc in ai_msg.tool_calls:
        tool_fn = tools_map[tc["name"]]
        result = tool_fn.invoke(tc)
        messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

print(messages[-1].content)
```

### 13.3 RAG Agent

```python
from langchain_core.tools import create_retriever_tool
from langchain.agents import create_agent
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

vectorstore = FAISS.from_texts(
    ["LangChain is a framework for LLM applications.", "..."],
    OpenAIEmbeddings(),
)
retriever = vectorstore.as_retriever()

retriever_tool = create_retriever_tool(
    retriever,
    name="search_knowledge_base",
    description="Search internal knowledge base. Use for questions about our products.",
)

agent = create_agent(
    model="openai:gpt-4o",
    tools=[retriever_tool],
    system_prompt="Answer questions using the knowledge base when relevant.",
)
```

### 13.4 带错误处理的工具

```python
from langchain_core.tools import tool, ToolException

@tool(handle_tool_error=True)
def fetch_url(url: str) -> str:
    """Fetch content from a URL."""
    if not url.startswith("https://"):
        raise ToolException("Only HTTPS URLs are supported.")
    # ... fetch logic
    return content
```

### 13.5 异步工具 + Agent

```python
import httpx
from langchain_core.tools import tool
from langchain.agents import create_agent

@tool
async def fetch_api(endpoint: str) -> str:
    """Fetch data from an API endpoint."""
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"https://api.example.com/{endpoint}")
        return resp.text

agent = create_agent(model="openai:gpt-4o", tools=[fetch_api])
result = await agent.ainvoke({"messages": [{"role": "user", "content": "Get users"}]})
```

---

## 14. 类型体系总览

```
RunnableSerializable[str | dict | ToolCall, Any]
└── BaseTool                           # 所有工具基类 ★★★
    ├── StructuredTool                 # 多参数工具（@tool 默认）★★★
    └── Tool                           # 单字符串输入（legacy）

@tool 装饰器                           # 函数 → BaseTool 的推荐入口 ★★★

工具相关 TypedDict / 异常
├── ToolCall                           # LLM 发出的调用请求
├── ToolCallChunk                      # 流式 tool call 块
├── ToolException                      # 工具执行错误
└── InvalidToolCall                    # 解析失败的 tool call

注入参数
├── InjectedToolArg                    # 注入参数基类
├── InjectedToolCallId                 # 注入 tool_call_id
├── ToolRuntime                        # Agent 运行时上下文（langchain.tools）
├── InjectedState                      # 注入 Agent 状态
└── InjectedStore                      # 注入持久化 Store

工具工厂 / 辅助
├── create_retriever_tool()            # Retriever → Tool
├── convert_runnable_to_tool()         # Runnable → Tool
├── render_text_description()          # 渲染工具描述文本
└── BaseToolkit                        # 工具集合基类

与 Messages 的关系
├── AIMessage.tool_calls               # 模型请求调用工具
└── ToolMessage                        # 工具执行结果返回给模型
```

---

## 15. 最佳实践

### 工具名称要清晰、唯一

```python
# ✅ 动词 + 名词，语义明确
@tool
def search_web(query: str) -> str: ...

@tool
def get_weather(city: str) -> str: ...

# ❌ 模糊名称
@tool
def do_stuff(x: str) -> str: ...
```

### Description 说明何时使用

```python
@tool
def search_web(query: str) -> str:
    """Search the internet for current information.

    Use when the user asks about recent events, current prices,
    or anything requiring up-to-date data. Do NOT use for
    general knowledge questions you can answer directly.
    """
```

### 参数类型要明确

```python
# ✅ 类型 + 描述
@tool(parse_docstring=True)
def book_flight(
    origin: str,
    destination: str,
    date: str,  # ISO format: YYYY-MM-DD
) -> str:
    """Book a flight.

    Args:
        origin: Departure city or airport code.
        destination: Arrival city or airport code.
        date: Travel date in YYYY-MM-DD format.
    """
```

### 一个工具做一件事

```python
# ✅ 职责单一
@tool
def search_arxiv(query: str) -> str: ...

@tool
def search_web(query: str) -> str: ...

# ❌ 一个工具包打天下
@tool
def do_everything(action: str, params: dict) -> str: ...
```

### 用 ToolException 处理可恢复错误

```python
# ✅ 让 Agent 知道出错原因，自行决定下一步
raise ToolException("API rate limit exceeded, try again in 60 seconds.")

# ❌ 裸 Exception 可能导致 Agent 崩溃
raise Exception("something went wrong")
```

### 敏感参数用 Injected，不要暴露给 LLM

```python
# ✅ user_id 由框架注入，不出现在 schema 中
@tool
def get_user_data(user_id: Annotated[str, InjectedToolArg]) -> str: ...

# ❌ 让 LLM 自己填 user_id
@tool
def get_user_data(user_id: str) -> str: ...
```

### 优先 create_agent，而非手写循环

```python
# ✅ Agent 自动处理循环、并行、错误
agent = create_agent(model="openai:gpt-4o", tools=tools)

# 手写循环适合学习或极简单场景
```

---

## 参考

- 源码：`libs/core/langchain_core/tools/`
- Agent：`libs/langchain_v1/langchain/agents/factory.py`（`create_agent`）
- 相关文档：同目录下的 `Runnable.md`、`Prompt.md`、`Messages.md`
- 官方文档：[Tools](https://docs.langchain.com/oss/python/langchain/tools)
