# LangChain Embeddings 详解

> 本文档介绍 LangChain 中 Embeddings（嵌入模型）的抽象与用法。
> 源码位于 `langchain-core` 的 `langchain_core.embeddings` 模块。

---

## 目录

- [1. 概述](#1-概述)
- [2. Embeddings 接口](#2-embeddings-接口)
- [3. 核心方法](#3-核心方法)
- [4. 与 VectorStore 的关系](#4-与-vectorstore-的关系)
- [5. 实战示例](#5-实战示例)
- [6. 最佳实践](#6-最佳实践)

---

## 1. 概述

**Embeddings** 将文本映射为固定维度的向量，语义相近的文本在向量空间中距离更近。

```
"LangChain tutorial" → [0.12, -0.34, 0.56, ...]  (1536 维)
"Python framework"   → [0.11, -0.33, 0.55, ...]  (相近)
"weather today"      → [-0.45, 0.22, ...]         (较远)
```

RAG 流程中的位置：

```
Document → embed_documents → VectorStore
Query    → embed_query     → similarity_search → Retriever
```

Partner 包提供实现：`OpenAIEmbeddings`、`HuggingFaceEmbeddings` 等。

---

## 2. Embeddings 接口

```python
class Embeddings(ABC):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def aembed_query(self, text: str) -> list[float]: ...
```

| 方法 | 用途 |
|------|------|
| `embed_documents` | 批量嵌入文档（入库） |
| `embed_query` | 嵌入单条查询（检索） |

部分模型对 query 和 document 使用不同 prompt，因此分开两个方法；多数实现两者相同。

---

## 3. 核心方法

### 3.1 嵌入文档

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectors = embeddings.embed_documents([
    "LangChain is a framework for LLM applications.",
    "Vector stores enable semantic search.",
])
# → list[list[float]]，每条文本一个向量
```

### 3.2 嵌入查询

```python
query_vector = embeddings.embed_query("What is LangChain?")
# → list[float]
```

### 3.3 异步

```python
vectors = await embeddings.aembed_documents(texts)
query_vec = await embeddings.aembed_query("query")
```

### 3.4 测试用 Fake Embeddings

```python
from langchain_core.embeddings import FakeEmbeddings, DeterministicFakeEmbedding

fake = FakeEmbeddings(size=1536)
fake = DeterministicFakeEmbedding(size=1536)  # 确定性，便于单测
```

---

## 4. 与 VectorStore 的关系

VectorStore 通常绑定 Embeddings，自动处理嵌入：

```python
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

vectorstore = InMemoryVectorStore(embedding=OpenAIEmbeddings())

# add_documents 内部会调用 embed_documents（只嵌一次）
vectorstore.add_documents(chunks)

# similarity_search 内部调用 embed_query
results = vectorstore.similarity_search("query")
```

### 手动嵌入 vs 自动嵌入

这是**两条互斥路径**，正常用法下**不会嵌两次**：

| 路径 | 谁负责 embed | 嵌入次数 |
|------|-------------|---------|
| `add_texts` / `add_documents` | VectorStore 内部 | **1 次** |
| 自己先 `embed_documents`，再传入已有向量 | 你自己 | **1 次**（前提是入库 API 只存向量、不再调 embed） |

```python
# ✅ 路径 A：交给 VectorStore（推荐，最常见）
vectorstore.add_documents(chunks)  # 内部 embed 一次

# ✅ 路径 B：自己先算好向量（例如复用缓存、离线批处理）
vectors = embeddings.embed_documents(texts)
# 再用「只接收向量」的 API 入库（部分 partner/community 向量库支持）
# 例如某些 FAISS / Chroma 集成提供 from_embeddings 或类似方法

# ❌ 错误：先手动 embed，又走 add_texts/add_documents
vectors = embeddings.embed_documents(texts)
vectorstore.add_texts(texts)  # 会再 embed 一次！浪费且可能不一致
```

`langchain-core` 的 `InMemoryVectorStore` 没有「传入预计算向量」的公开 API，入库请直接用 `add_documents`。若需复用已算好的 embedding，需查具体向量库实现（如 FAISS、Chroma）是否支持 `from_embeddings` 等方法。

查询侧可以手动 embed 后搜索，同样只嵌一次：

```python
query_vector = embeddings.embed_query("What is LangChain?")
docs = vectorstore.similarity_search_by_vector(query_vector, k=3)
```

---

## 5. 实战示例

### RAG 入库

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

vectorstore = InMemoryVectorStore(embedding=OpenAIEmbeddings())
vectorstore.add_documents(chunks)
```

### 语义相似度

```python
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

v1 = embeddings.embed_query("machine learning")
v2 = embeddings.embed_query("deep learning")
v3 = embeddings.embed_query("cooking recipes")

print(cosine_similarity(v1, v2))  # 较高
print(cosine_similarity(v1, v3))  # 较低
```

---

## 6. 最佳实践

- **query / document 分离**：检索时用 `embed_query`，入库用 `embed_documents`
- **批量嵌入**：`embed_documents` 比循环 `embed_query` 更高效
- **维度一致**：同一 VectorStore 必须使用相同 embedding 模型
- **单测** 用 `DeterministicFakeEmbedding`，避免 API 调用
- **长文本** 先 split 再 embed，不要 embed 整本书

---

## 参考

- 源码：`libs/core/langchain_core/embeddings/`
- 相关：`VectorStore.md`、`Retriever.md`、`Document.md`
