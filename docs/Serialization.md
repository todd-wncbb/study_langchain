# LangChain Serialization 详解

> 本文档介绍 LangChain 中序列化（Load / Serializable）机制。
> 源码位于 `langchain-core` 的 `langchain_core.load` 模块。

---

## 目录

- [1. 概述](#1-概述)
- [2. Serializable 基类](#2-serializable-基类)
- [3. dump / load API](#3-dump--load-api)
- [4. 序列化格式](#4-序列化格式)
- [5. 支持 Serializable 的类型](#5-支持-serializable-的类型)
- [6. 实战示例](#6-实战示例)
- [7. 最佳实践](#7-最佳实践)

---

## 1. 概述

LangChain 大量组件继承 **`Serializable`**，支持 JSON 序列化与反序列化，便于：

- 持久化 Chain / Prompt / Tool 配置
- LangServe 部署
- LangGraph checkpoint 部分场景
- 跨进程传递对象

```
Python 对象 → dumpd/dumps → JSON → load/loads → Python 对象
```

---

## 2. Serializable 基类

```python
from langchain_core.load.serializable import Serializable

class MyComponent(Serializable):
    value: str

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        return ["my_pkg", "components"]
```

关键方法：

| 方法 | 说明 |
|------|------|
| `is_lc_serializable()` | 是否可序列化 |
| `get_lc_namespace()` | 反序列化时的模块路径 |
| `lc_id()` | 唯一标识符 |

---

## 3. dump / load API

```python
from langchain_core.load import dumpd, dumps, load, loads

# 对象 → dict
data = dumpd(prompt)

# 对象 → JSON 字符串
json_str = dumps(chain)

# dict → 对象
restored = load(data)

# JSON 字符串 → 对象
restored = loads(json_str)
```

### 与旧 API 对比

| 旧（deprecated） | 新（推荐） |
|-----------------|-----------|
| `prompt.save("file.yaml")` | `dumps` + 写文件 |
| `load_prompt("file.yaml")` | 读文件 + `loads` |
| `prompt.dict()` | `dumpd` |

---

## 4. 序列化格式

LangChain 使用带命名空间的 constructor 格式：

```json
{
  "lc": 1,
  "type": "constructor",
  "id": ["langchain", "prompts", "chat", "ChatPromptTemplate"],
  "kwargs": {
    "messages": [...]
  }
}
```

特殊类型：
- `"type": "secret"` — API Key 等敏感信息
- `"type": "not_implemented"` — 无法序列化的对象

---

## 5. 支持 Serializable 的类型

Core 中多数 Runnable 和配置类可序列化：

| 类型 | 示例 |
|------|------|
| Prompt | `ChatPromptTemplate`, `PromptTemplate` |
| Runnable | `RunnableSequence`, `RunnableLambda`（有限） |
| Tool | `StructuredTool` |
| Message | `HumanMessage`, `AIMessage` |
| Document | `Document` |
| Output Parser | `StrOutputParser`, `JsonOutputParser` |

**注意**：含 closure、自定义 callable、非 serializable 对象的 Chain 可能无法完整反序列化。

---

## 6. 实战示例

### 保存和加载 Prompt

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.load import dumpd, load
import json

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}."),
    ("human", "{input}"),
])

# 保存
with open("prompt.json", "w") as f:
    json.dump(dumpd(prompt), f)

# 加载
with open("prompt.json") as f:
    restored = load(json.load(f))
```

### 序列化 Chain（可序列化部分）

```python
from langchain_core.load import dumps, loads

chain = prompt | llm | StrOutputParser()
serialized = dumps(chain)
restored_chain = loads(serialized)
```

---

## 7. 最佳实践

- 新代码用 **`dumpd`/`dumps`/`load`/`loads`**，不用 deprecated `save()`
- 序列化前确认 **`is_lc_serializable()`**
- **API Key** 用环境变量，不要硬编码进序列化 JSON
- 含 **`RunnableLambda` 匿名函数** 的链通常无法跨机器恢复
- LangServe 部署依赖 Serializable 组件

---

## 参考

- 源码：`libs/core/langchain_core/load/`
- 相关：`Runnable.md`、`Prompt.md`
