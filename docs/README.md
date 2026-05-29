# LangChain Core 概念文档索引

> 本目录包含 `langchain-core` 核心概念的详细中文文档，便于学习和查阅。

---

## 文档列表

### 基础抽象

| 文档 | 说明 |
|------|------|
| [Runnable.md](./Runnable.md) | 可组合工作单元，LCEL 的基础 |
| [Prompt.md](./Prompt.md) | 提示词模板（PromptTemplate / ChatPromptTemplate） |
| [Messages.md](./Messages.md) | 对话消息（Human / AI / System / Tool） |
| [LanguageModels.md](./LanguageModels.md) | 语言模型（Chat Model / LLM） |
| [OutputParser.md](./OutputParser.md) | LLM 输出解析器 |

### 工具与 Agent

| 文档 | 说明 |
|------|------|
| [Tools.md](./Tools.md) | 工具定义与 `@tool` 装饰器 |
| [Callbacks.md](./Callbacks.md) | 回调、Tracing、LangSmith |

### RAG 相关

| 文档 | 说明 |
|------|------|
| [Document.md](./Document.md) | 文档对象与 Document Loader |
| [Embeddings.md](./Embeddings.md) | 文本嵌入模型 |
| [VectorStore.md](./VectorStore.md) | 向量存储与相似度搜索 |
| [Retriever.md](./Retriever.md) | 检索器抽象 |
| [Indexing.md](./Indexing.md) | 增量索引与去重 |

### 其他

| 文档 | 说明 |
|------|------|
| [ExampleSelector.md](./ExampleSelector.md) | Few-Shot 动态示例选择 |
| [Serialization.md](./Serialization.md) | 对象序列化（dump / load） |
| [ChatHistory.md](./ChatHistory.md) | 多轮对话历史管理 |

---

## 概念关系图

```
                    ┌─────────────┐
                    │  Runnable   │  ← 一切皆可组合
                    └──────┬──────┘
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
    ┌────────────┐  ┌─────────────┐  ┌──────────┐
    │   Prompt   │  │ LanguageModel│  │  Output  │
    │            │  │  (Chat/LLM)  │  │  Parser  │
    └─────┬──────┘  └──────┬───────┘  └──────────┘
          │                │
          ▼                ▼
    ┌────────────┐  ┌─────────────┐
    │  Messages  │  │    Tools    │
    └────────────┘  └──────┬──────┘
                             │
    RAG 路径：                 ▼
    Document → Embeddings → VectorStore → Retriever → RAG Chain
                    ↑
              Indexing（增量入库）

    横切关注点：
    Callbacks / Tracing | Serialization | ChatHistory | ExampleSelector
```

---

## 典型 LCEL 链

```python
chain = (
    ChatPromptTemplate.from_template("{question}")  # Prompt
    | ChatOpenAI(model="gpt-4o")                     # LanguageModel
    | StrOutputParser()                              # OutputParser
)
```

## 典型 RAG 链

```python
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

## 典型 Agent

```python
from langchain.agents import create_agent

agent = create_agent(model="openai:gpt-4o", tools=[...])
```

---

## 源码位置

所有概念均定义在 `libs/core/langchain_core/` 下。Partner 集成（OpenAI、Anthropic 等）在 `libs/partners/`。

官方文档：https://docs.langchain.com/oss/python/langchain/overview
