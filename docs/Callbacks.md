# LangChain Callbacks 详解

> 本文档介绍 LangChain 中 Callbacks（回调）与 Tracers（追踪器）的机制与用法。
> 源码位于 `langchain_core.callbacks` 和 `langchain_core.tracers`。

---

## 目录

- [1. 概述](#1-概述)
- [2. 工作原理](#2-工作原理)
- [3. BaseCallbackHandler](#3-basecallbackhandler)
- [4. 内置 Handler](#4-内置-handler)
- [5. 传递 Callbacks](#5-传递-callbacks)
- [6. Tracers 与 LangSmith](#6-tracers-与-langsmith)
- [7. 自定义事件](#7-自定义事件)
- [8. 实战示例](#8-实战示例)
- [9. 最佳实践](#9-最佳实践)

---

## 1. 概述

**Callbacks** 监听 LangChain 运行过程中的事件：LLM 开始/结束、Token 流、Tool 执行、Retriever 查询等。

用途：
- **调试** — 打印中间步骤
- **Tracing** — LangSmith 可视化
- **监控** — 延迟、token 用量
- **日志** — 写入文件

---

## 2. 工作原理

```
chain.invoke(input, config={"callbacks": [handler]})
        ↓
CallbackManager 在 run 生命周期触发事件
        ↓
on_chain_start → on_llm_start → on_llm_new_token → on_llm_end → on_chain_end
```

事件按 **Run** 树组织：Chain Run 下可有 LLM Run、Tool Run 等子 Run。

### 主要事件类型

| 组件 | 事件 |
|------|------|
| Chain | `on_chain_start` / `on_chain_end` / `on_chain_error` |
| LLM | `on_llm_start` / `on_llm_new_token` / `on_llm_end` / `on_llm_error` |
| Chat Model | `on_chat_model_start` / `on_chat_model_end` |
| Tool | `on_tool_start` / `on_tool_end` / `on_tool_error` |
| Retriever | `on_retriever_start` / `on_retriever_end` |

---

## 3. BaseCallbackHandler

```python
from langchain_core.callbacks import BaseCallbackHandler

class MyHandler(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        print("LLM started")

    def on_llm_end(self, response, **kwargs):
        print("LLM ended")

    def on_tool_start(self, serialized, input_str, **kwargs):
        print(f"Tool started: {input_str}")
```

异步版本：`AsyncCallbackHandler`。

---

## 4. 内置 Handler

| Handler | 说明 |
|---------|------|
| `StdOutCallbackHandler` | 标准输出日志 |
| `StreamingStdOutCallbackHandler` | 流式 token 打印 |
| `FileCallbackHandler` | 写入文件 |
| `UsageMetadataCallbackHandler` | 收集 token 用量 |
| `ConsoleCallbackHandler` | Tracer，控制台格式化输出 |
| `LangChainTracer` | 上报 LangSmith |

```python
from langchain_core.callbacks import StreamingStdOutCallbackHandler

llm.invoke("Hello", config={"callbacks": [StreamingStdOutCallbackHandler()]})
```

### Token 用量

```python
from langchain_core.callbacks import get_usage_metadata_callback

with get_usage_metadata_callback() as cb:
    llm.invoke("Hello")
    print(cb.usage_metadata)
```

---

## 5. 传递 Callbacks

### 单次调用

```python
chain.invoke(input, config={"callbacks": [handler1, handler2]})
```

### 预绑定

```python
chain_with_cb = chain.with_config(callbacks=[handler])
```

### 全局 Debug

```python
from langchain_core.globals import set_debug, set_verbose

set_debug(True)    # 详细日志
set_verbose(True)  # 打印 LLM 输出
```

### 自动传播

子 Runnable 自动继承父级 config 中的 callbacks（通过 ContextVar）。

---

## 6. Tracers 与 LangSmith

**Tracer** 是特殊的 CallbackHandler，构建 Run 树并上报。

```python
from langchain_core.tracers import LangChainTracer

tracer = LangChainTracer(project_name="my-project")
chain.invoke(input, config={"callbacks": [tracer]})
```

### LangSmith 环境变量

```python
import os
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "your-key"
os.environ["LANGSMITH_PROJECT"] = "my-project"

# 之后所有 invoke 自动 trace
chain.invoke(input)
```

### Log Stream

```python
from langchain_core.tracers import LogStreamCallbackHandler

handler = LogStreamCallbackHandler()
async for event in chain.astream_events(input, version="v2"):
    print(event)
```

---

## 7. 自定义事件

```python
from langchain_core.callbacks import dispatch_custom_event

def my_tool(x: str) -> str:
    dispatch_custom_event("tool_progress", {"step": 1, "msg": "Processing..."})
    return x.upper()
```

---

## 8. 实战示例

### 调试链

```python
from langchain_core.tracers import ConsoleCallbackHandler

chain.invoke(
    {"question": "What is AI?"},
    config={"callbacks": [ConsoleCallbackHandler()]},
)
```

### 监控 Token

```python
from langchain_core.callbacks import get_usage_metadata_callback

with get_usage_metadata_callback() as cb:
    agent.invoke({"messages": [...]})
    print(f"Total tokens: {cb.usage_metadata}")
```

---

## 9. 最佳实践

- **开发** 用 `set_debug(True)` 或 `ConsoleCallbackHandler`
- **生产** 用 LangSmith 或自定义 Handler，避免 `set_debug`
- Callbacks 通过 **config 传播**，无需每层手动传
- **Handler 要轻量**，避免阻塞主流程
- 敏感数据注意 **metadata 脱敏**

---

## 参考

- 源码：`libs/core/langchain_core/callbacks/`、`tracers/`
- 相关：`Runnable.md`（RunnableConfig）
