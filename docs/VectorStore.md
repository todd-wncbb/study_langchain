# LangChain VectorStore 详解

> 本文档介绍 LangChain 中 VectorStore（向量存储）的抽象与用法。
> 源码位于 `langchain-core` 的 `langchain_core.vectorstores` 模块。

---

## 目录

- [1. 概述](#1-概述)
- [2. VectorStore 接口](#2-vectorstore-接口)
- [3. 核心操作](#3-核心操作)
- [4. 检索方式](#4-检索方式)
- [5. VectorStoreRetriever](#5-vectorstoreretriever)
- [6. InMemoryVectorStore](#6-inmemoryvectorstore)
- [7. 与 RAG 集成](#7-与-rag-集成)
- [8. 最佳实践](#8-最佳实践)

---

## 1. 概述

**VectorStore** 存储文本的 embedding 向量，支持按语义相似度检索。

```
Documents → Embeddings → Vectors → VectorStore
Query     → Embedding  → Vector  → similarity_search → Top-K Documents
```

`langchain-core` 只定义接口和 `InMemoryVectorStore`；具体实现（FAISS、Chroma、Pinecone 等）在 partner / community 包。

VectorStore **不是** Retriever，但可通过 `.as_retriever()` 转为 Retriever。

---

## 2. VectorStore 接口

```python
class VectorStore(ABC):
    def add_texts(texts, metadatas, ids) -> list[str]: ...
    def add_documents(documents) -> list[str]: ...
    def similarity_search(query, k=4) -> list[Document]: ...
    def similarity_search_with_score(query, k=4) -> list[tuple[Document, float]]: ...
    def as_retriever(**kwargs) -> VectorStoreRetriever: ...
    def delete(ids) -> None: ...
```

---

## 3. 核心操作

### 3.1 添加数据

```python
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

vs = InMemoryVectorStore(embedding=OpenAIEmbeddings())

# 方式 1：文本 + metadata
ids = vs.add_texts(
    texts=["LangChain is great", "Python is popular"],
    metadatas=[{"source": "doc1"}, {"source": "doc2"}],
)

# 方式 2：Document 对象
from langchain_core.documents import Document

vs.add_documents([
    Document(page_content="...", metadata={"page": 1}),
])
```

### 3.2 相似度搜索

```python
docs = vs.similarity_search("What is LangChain?", k=3)

# 带分数
results = vs.similarity_search_with_score("query", k=3)
for doc, score in results:
    print(score, doc.page_content)
```

### 3.3 按向量搜索

```python
query_vector = embeddings.embed_query("query")
docs = vs.similarity_search_by_vector(query_vector, k=3)
```

### 3.4 删除

```python
vs.delete(ids=["id1", "id2"])
```

---

## 4. 检索方式

| 方法 | 说明 |
|------|------|
| `similarity_search` | 向量距离最近 |
| `max_marginal_relevance_search` | MMR，平衡相关性与多样性 |
| `similarity_search_with_score` | 返回相似度分数 |

### MMR 示例

```python
docs = vs.max_marginal_relevance_search(
    "machine learning",
    k=4,
    fetch_k=20,       # 先取 20 个候选
    lambda_mult=0.5,  # 0=最多样，1=最相关
)
```

---

## 5. VectorStoreRetriever

```python
retriever = vs.as_retriever(
    search_type="similarity",       # 或 "mmr"
    search_kwargs={"k": 4},
)

docs = retriever.invoke("What is LangChain?")
```

Retriever 是 Runnable：`str → list[Document]`。

---

## 6. InMemoryVectorStore

Core 内置的内存向量库，适合测试和小规模数据：

```python
from langchain_core.vectorstores import InMemoryVectorStore

vs = InMemoryVectorStore(embedding=OpenAIEmbeddings())
vs.add_texts(["hello", "world"])
vs.similarity_search("hello")
```

生产环境常用 FAISS、Chroma、PGVector 等（community / partner 包）。

---

## 7. 与 RAG 集成

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

retriever = vs.as_retriever(search_kwargs={"k": 3})

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | ChatPromptTemplate.from_template("Context:\n{context}\n\nQ: {question}")
    | llm
    | StrOutputParser()
)

rag_chain.invoke("What is LangChain?")
```

---

## 8. 最佳实践

- **metadata** 存 source、page、timestamp，便于引用和过滤
- **chunk 大小** 与 embedding 模型匹配（通常 500–1000 tokens）
- **MMR** 在结果重复度高时使用
- **as_retriever()** 接入 LCEL / Agent，而非直接 `similarity_search`
- **Indexing API**（见 `Indexing.md`）避免重复入库
- 生产选型考虑持久化、混合搜索、权限隔离

---

## 参考

- 源码：`libs/core/langchain_core/vectorstores/`
- 相关：`Embeddings.md`、`Retriever.md`、`Document.md`、`Indexing.md`
