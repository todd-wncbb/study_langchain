# LangChain Retriever 详解

> 本文档介绍 LangChain 中 Retriever（检索器）的抽象与用法。
> 源码位于 `langchain-core` 的 `langchain_core.retrievers` 模块。

---

## 目录

- [1. 概述](#1-概述)
- [2. Retriever vs VectorStore](#2-retriever-vs-vectorstore)
- [3. BaseRetriever 接口](#3-baseretriever-接口)
- [4. 常见 Retriever 来源](#4-常见-retriever-来源)
- [5. 自定义 Retriever](#5-自定义-retriever)
- [6. 与 LCEL / RAG 集成](#6-与-lcel--rag-集成)
- [7. 最佳实践](#7-最佳实践)

---

## 1. 概述

**Retriever** 根据文本 **query** 返回相关的 `Document` 列表：

```
query: str → Retriever.invoke() → list[Document]
```

比 VectorStore **更通用**：
- VectorStore 必须存储向量
- Retriever 只需「给定 query，返回文档」—— 可以是向量搜索、BM25、SQL、API、混合检索等

Retriever 是 **Runnable**，支持 `invoke` / `batch` / `stream`。

---

## 2. Retriever vs VectorStore

| | VectorStore | Retriever |
|---|-------------|-----------|
| 职责 | 存储 + 搜索向量 | 检索文档（抽象） |
| 输入 | query + 搜索参数 | query |
| 输出 | `list[Document]` | `list[Document]` |
| 关系 | 可通过 `.as_retriever()` 变成 Retriever | 更上层抽象 |

```python
# VectorStore → Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 直接使用 Retriever 接口
docs = retriever.invoke("What is LangChain?")
```

RAG 链中通常使用 **Retriever**，而非直接调用 VectorStore。

---

## 3. BaseRetriever 接口

```python
class BaseRetriever(RunnableSerializable[str, list[Document]], ABC):
    tags: list[str] | None
    metadata: dict | None
    verbose: bool

    def invoke(query: str, config=None) -> list[Document]: ...
    def batch(queries: list[str]) -> list[list[Document]]: ...
```

子类实现：
- `_get_relevant_documents(query)` — 同步检索逻辑
- `_aget_relevant_documents(query)` — 可选 async 原生实现

---

## 4. 常见 Retriever 来源

### 4.1 VectorStoreRetriever

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",  # 或 "mmr"
    search_kwargs={"k": 5, "filter": {"source": "manual"}},
)
```

### 4.2 create_retriever_tool（Agent 用）

```python
from langchain_core.tools import create_retriever_tool

tool = create_retriever_tool(
    retriever,
    name="search_docs",
    description="Search internal documentation.",
)
```

### 4.3 社区 / Partner 实现

- `MultiQueryRetriever` — LLM 生成多个 query 再检索
- `EnsembleRetriever` — 多 Retriever 融合
- `ParentDocumentRetriever` — 小块检索、大块返回
- `SelfQueryRetriever` — 自然语言 → metadata filter

（多数在 `langchain` / `langchain-community` 包）

---

## 5. 自定义 Retriever

```python
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

class SimpleRetriever(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query: str) -> list[Document]:
        # 简单关键词匹配示例
        return [d for d in self.docs if query.lower() in d.page_content.lower()]

retriever = SimpleRetriever(docs=[
    Document(page_content="LangChain is a framework."),
    Document(page_content="Python is a language."),
])

retriever.invoke("LangChain")
```

---

## 6. 与 LCEL / RAG 集成

```python
from langchain_core.runnables import RunnablePassthrough

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)
```

Retriever 也可 `batch` 并行处理多个 query：

```python
results = retriever.batch(["query1", "query2"])
```

---

## 7. 最佳实践

- RAG 链路用 **Retriever** 而非裸 VectorStore
- **`search_kwargs`** 调 k、filter、score threshold
- 复杂检索逻辑封装为自定义 `BaseRetriever`
- 结合 **`create_retriever_tool`** 给 Agent 用
- Tracing：Retriever 调用自动带 `ls_retriever_name` 等 metadata

---

## 参考

- 源码：`libs/core/langchain_core/retrievers.py`
- 相关：`VectorStore.md`、`Document.md`、`Tools.md`
