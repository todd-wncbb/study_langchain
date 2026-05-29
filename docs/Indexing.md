# LangChain Indexing 详解

> 本文档介绍 LangChain 中 Indexing（索引）API 的用法。
> 源码位于 `langchain-core` 的 `langchain_core.indexing` 模块。

---

## 目录

- [1. 概述](#1-概述)
- [2. 解决的问题](#2-解决的问题)
- [3. 核心组件](#3-核心组件)
- [4. index / aindex API](#4-index--aindex-api)
- [5. RecordManager](#5-recordmanager)
- [6. 实战示例](#6-实战示例)
- [7. 最佳实践](#7-最佳实践)

---

## 1. 概述

**Indexing API** 帮助将 Document 批量写入 VectorStore，同时：

- **避免重复** — 相同内容不重复入库
- **增量更新** — 内容变更时更新，删除已移除文档
- **幂等** — 多次运行 index 结果一致

适用于需要定期同步数据源（Wiki、Git 仓库、数据库）到向量库的生产场景。

---

## 2. 解决的问题

 naive 方式的问题：

```python
# ❌ 每次全量 add，产生大量重复
vectorstore.add_documents(all_docs)
```

Indexing API：

```python
# ✅ 去重 + 增量
from langchain_core.indexing import index

index(docs, record_manager, vectorstore, cleanup="incremental")
```

---

## 3. 核心组件

| 组件 | 说明 |
|------|------|
| `index()` / `aindex()` | 主入口，同步/异步索引 |
| `RecordManager` | 记录已索引文档的 hash 与来源 |
| `InMemoryRecordManager` | 内存实现（测试用） |
| `IndexingResult` | 索引结果统计 |
| `DocumentIndex` | 文档索引抽象 |

---

## 4. index / aindex API

```python
from langchain_core.indexing import index, InMemoryRecordManager
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

record_manager = InMemoryRecordManager(namespace="my-app")
record_manager.create_schema()

vectorstore = InMemoryVectorStore(embedding=OpenAIEmbeddings())

result = index(
    docs,
    record_manager,
    vectorstore,
    cleanup="incremental",  # 删除源中已不存在的文档
    source_id_key="source",  # metadata 中标识来源的 key
)

print(result)
# IndexingResult(num_added=10, num_updated=2, num_skipped=5, num_deleted=1)
```

### 主要参数

| 参数 | 说明 |
|------|------|
| `docs` | 待索引的 Document 列表 |
| `record_manager` | 记录管理器 |
| `vectorstore` | 目标向量库 |
| `cleanup` | `"incremental"` 增量清理 / `"full"` 全量替换 |
| `source_id_key` | metadata 字段，标识文档来源 |
| `batch_size` | 批处理大小 |

---

## 5. RecordManager

RecordManager 跟踪：
- 文档 content hash
- 来源 ID
- 写入 vectorstore 的时间

生产环境应使用持久化实现（如 SQL），而非 `InMemoryRecordManager`。

```python
from langchain_core.indexing import InMemoryRecordManager

rm = InMemoryRecordManager(namespace="prod-kb")
rm.create_schema()
```

`namespace` 隔离不同应用/环境的索引记录。

---

## 6. 实战示例

### 定期同步文档

```python
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def sync_docs():
    loader = DirectoryLoader("./docs", glob="**/*.md")
    raw_docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(raw_docs)

    # 确保每个 chunk 有 source
    for doc in chunks:
        doc.metadata.setdefault("source", doc.metadata.get("source", "unknown"))

    result = index(
        chunks,
        record_manager,
        vectorstore,
        cleanup="incremental",
        source_id_key="source",
    )
    return result
```

---

## 7. 最佳实践

- Document **metadata 必须有 source_id_key**，否则无法增量清理
- 生产用 **持久化 RecordManager**
- 定期任务调用 `index()`，而非裸 `add_documents`
- 配合 **Document Loader + Splitter**  pipeline
- 首次全量后可改 `cleanup="incremental"`

---

## 参考

- 源码：`libs/core/langchain_core/indexing/`
- 相关：`VectorStore.md`、`Document.md`
