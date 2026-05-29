# LangChain Chat History 详解

> 本文档介绍 LangChain 中 Chat Message History（对话历史）的管理机制。
> 源码位于 `langchain-core` 的 `langchain_core.chat_history` 模块。

---

## 目录

- [1. 概述](#1-概述)
- [2. BaseChatMessageHistory](#2-basechatmessagehistory)
- [3. RunnableWithMessageHistory](#3-runnablewithmessagehistory)
- [4. 常见实现](#4-常见实现)
- [5. 与 Agent / LangGraph 的关系](#5-与-agent--langgraph-的关系)
- [6. 实战示例](#6-实战示例)
- [7. 最佳实践](#7-最佳实践)

---

## 1. 概述

多轮对话需要**持久化消息历史**。LangChain 通过 `BaseChatMessageHistory` 抽象存储，`RunnableWithMessageHistory` 自动读写历史。

```
Session 1: [Human, AI, Human, AI, ...]
Session 2: [Human, AI, ...]
         ↑ 按 session_id 隔离
```

---

## 2. BaseChatMessageHistory

```python
from langchain_core.chat_history import BaseChatMessageHistory

class BaseChatMessageHistory(ABC):
    @property
    def messages(self) -> list[BaseMessage]: ...

    def add_messages(self, messages: Sequence[BaseMessage]) -> None: ...
    async def aadd_messages(self, messages) -> None: ...

    def clear(self) -> None: ...
    async def aclear(self) -> None: ...
```

实现指南：
- 优先实现 **`add_messages`**（批量），而非逐条 `add_message`
- 提供 async 变体以支持高并发

### 自定义文件存储示例

```python
import json
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import messages_from_dict, message_to_dict

class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, file_path: str):
        self.file_path = file_path

    @property
    def messages(self) -> list[BaseMessage]:
        try:
            with open(self.file_path) as f:
                return messages_from_dict(json.load(f))
        except FileNotFoundError:
            return []

    def add_messages(self, messages):
        existing = self.messages
        existing.extend(messages)
        with open(self.file_path, "w") as f:
            json.dump([message_to_dict(m) for m in existing], f)

    def clear(self):
        with open(self.file_path, "w") as f:
            json.dump([], f)
```

---

## 3. RunnableWithMessageHistory

为任意 Runnable 链自动注入历史：

```python
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

chain = prompt | llm

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,           # (session_id) -> BaseChatMessageHistory
    input_messages_key="question",
    history_messages_key="history",
)

# 调用时必须传 session_id
chain_with_history.invoke(
    {"question": "My name is Alice"},
    config={"configurable": {"session_id": "user-123"}},
)

chain_with_history.invoke(
    {"question": "What's my name?"},
    config={"configurable": {"session_id": "user-123"}},
)
```

### get_session_history 工厂

```python
store: dict[str, BaseChatMessageHistory] = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = FileChatMessageHistory(f"./sessions/{session_id}.json")
    return store[session_id]
```

---

## 4. 常见实现

| 实现 | 包 | 说明 |
|------|-----|------|
| `InMemoryChatMessageHistory` | `langchain-core` | 内存，测试用 |
| `FileChatMessageHistory` | community | 文件 |
| `RedisChatMessageHistory` | community | Redis |
| `PostgresChatMessageHistory` | community | PostgreSQL |
| `MongoDBChatMessageHistory` | community | MongoDB |

---

## 5. 与 Agent / LangGraph 的关系

| 方案 | 适用 |
|------|------|
| `RunnableWithMessageHistory` | 简单 LCEL 多轮链 |
| `create_agent` + Checkpointer | LangGraph 状态持久化（**生产推荐**） |
| 手动 `list[BaseMessage]` | 原型 / 学习 |

LangGraph Checkpointer 可持久化完整 Agent 状态（含 tool calls），比仅存 messages 更强大。

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="openai:gpt-4o",
    tools=[...],
    checkpointer=InMemorySaver(),
)

agent.invoke(
    {"messages": [{"role": "user", "content": "Hello"}]},
    config={"configurable": {"thread_id": "session-1"}},
)
```

---

## 6. 实战示例

### 带历史的 QA 链

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

histories: dict[str, InMemoryChatMessageHistory] = {}

def get_history(session_id: str):
    if session_id not in histories:
        histories[session_id] = InMemoryChatMessageHistory()
    return histories[session_id]

chain_with_history = RunnableWithMessageHistory(
    prompt | llm | StrOutputParser(),
    get_history,
    input_messages_key="input",
    history_messages_key="history",
)

config = {"configurable": {"session_id": "demo"}}
print(chain_with_history.invoke({"input": "Hi, I'm Bob"}, config=config))
print(chain_with_history.invoke({"input": "What's my name?"}, config=config))
```

---

## 7. 最佳实践

- 生产用 **Redis / Postgres** 等持久化，不用 InMemory
- **`session_id` / `thread_id`** 与用户/session 绑定
- 长对话配合 **`trim_messages`** 控制 context 长度
- 复杂 Agent 优先 **LangGraph Checkpointer**
- 批量写入用 **`add_messages`**，减少 I/O

---

## 参考

- 源码：`libs/core/langchain_core/chat_history.py`
- 相关：`Messages.md`、`Prompt.md`（MessagesPlaceholder）
