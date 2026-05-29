# LangChain Document 详解

> 本文档介绍 LangChain 中 Document（文档）与 Document Loader 的抽象与用法。
> 源码位于 `langchain_core.documents` 和 `langchain_core.document_loaders`。

---

## 目录

- [1. 概述](#1-概述)
- [2. Document vs Message Content](#2-document-vs-message-content)
- [3. Document 结构](#3-document-结构)
- [4. Blob — 原始数据](#4-blob--原始数据)
- [5. BaseLoader — 文档加载器](#5-baseloader--文档加载器)
- [6. Document 处理](#6-document-处理)
- [7. 实战：从文件到 RAG](#7-实战从文件到-rag)
- [8. 最佳实践](#8-最佳实践)

---

## 1. 概述

**Document** 是 RAG、VectorStore、Retriever 流程中的基本数据单元，表示一段可检索的文本及其元数据。

```
PDF / Web / DB → Loader → list[Document] → Splitter → Chunks → VectorStore
```

---

## 2. Document vs Message Content

| | Document | Message ContentBlock |
|---|----------|---------------------|
| 用途 | 检索、RAG、向量库 | LLM 对话 I/O |
| 模块 | `langchain_core.documents` | `langchain_core.messages.content` |
| 示例 | PDF 切块存入 FAISS | 聊天中发送的图片 |

两者都可表示文本/文件，但架构职责不同，不要混用。

---

## 3. Document 结构

```python
from langchain_core.documents import Document

doc = Document(
    page_content="LangChain is a framework for LLM applications.",
    metadata={"source": "intro.md", "page": 1},
    id="doc-uuid-123",  # 可选，向量库去重用
)
```

| 字段 | 说明 |
|------|------|
| `page_content` | 正文文本 |
| `metadata` | 任意 JSON 可序列化元数据 |
| `id` | 可选唯一 ID |

继承 `BaseMedia` → `Serializable`，可序列化。

---

## 4. Blob — 原始数据

`Blob` 表示原始字节/文本，Loader 用它解耦「读文件」与「解析内容」：

```python
from langchain_core.documents import Blob

blob = Blob.from_path("/path/to/file.pdf")
blob = Blob.from_data("Hello, world!", mime_type="text/plain")

text = blob.as_string()
data = blob.as_bytes()
```

---

## 5. BaseLoader — 文档加载器

`langchain-core` 定义加载器接口；具体实现（PDF、Web、Notion 等）在 community 包。

```python
from langchain_core.document_loaders import BaseLoader

class MyLoader(BaseLoader):
    def lazy_load(self):
        """生成器，逐条 yield Document，避免一次加载全部到内存。"""
        for item in self.data_source:
            yield Document(page_content=item["text"], metadata=item["meta"])

loader = MyLoader()
docs = loader.load()           # list[Document]
docs = list(loader.lazy_load())
docs = await loader.aload()
```

### Core 内置

| 类 | 说明 |
|----|------|
| `BaseLoader` | 加载器抽象基类 |
| `BlobLoader` | 从 Blob 加载 |
| `BaseBlobParser` | 解析 Blob → Document |
| `LangSmithLoader` | 从 LangSmith 数据集加载 |

### Community 示例（非 core）

```python
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader

loader = PyPDFLoader("report.pdf")
docs = loader.load()

loader = WebBaseLoader("https://example.com")
docs = loader.load()
```

---

## 6. Document 处理

Core 定义处理抽象（实现在 community / 其他包）：

### BaseDocumentTransformer

转换 Document 列表（如清洗、翻译）：

```python
from langchain_core.documents import BaseDocumentTransformer
```

### BaseDocumentCompressor

压缩检索结果（如 LLM 提取相关片段）：

```python
from langchain_core.documents import BaseDocumentCompressor
```

### Text Splitter（langchain-text-splitters 包）

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = splitter.split_documents(docs)
```

`BaseLoader.load_and_split()` 可一步完成 load + split（不推荐 override）。

---

## 7. 实战：从文件到 RAG

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

# 1. 加载
loader = PyPDFLoader("manual.pdf")
docs = loader.load()

# 2. 切块
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 3. 入库
vs = InMemoryVectorStore(embedding=OpenAIEmbeddings())
vs.add_documents(chunks)

# 4. 检索
retriever = vs.as_retriever(search_kwargs={"k": 4})
docs = retriever.invoke("How to install?")
```

---

## 8. 最佳实践

- **metadata** 务必包含 `source`，便于溯源
- **lazy_load** 处理大文件，避免 OOM
- **chunk_size** 按 embedding 模型和文档类型调整
- Document 用于 **RAG**；聊天图片用 **Message ContentBlock**
- 加载 + 解析分离时用 **Blob + BaseBlobParser** 模式

---

## 参考

- 源码：`libs/core/langchain_core/documents/`、`document_loaders/`
- 相关：`VectorStore.md`、`Retriever.md`、`Embeddings.md`
