# LangChain Example Selector 详解

> 本文档介绍 LangChain 中 Example Selector（示例选择器）的用法。
> 源码位于 `langchain-core` 的 `langchain_core.example_selectors` 模块。

---

## 目录

- [1. 概述](#1-概述)
- [2. BaseExampleSelector](#2-baseexampleselector)
- [3. 内置 Selector](#3-内置-selector)
- [4. 与 Few-Shot Prompt 集成](#4-与-few-shot-prompt-集成)
- [5. 实战示例](#5-实战示例)
- [6. 最佳实践](#6-最佳实践)

---

## 1. 概述

**Example Selector** 从候选示例库中**动态选择**与当前输入最相关的示例，用于 Few-Shot Prompt。

```
固定示例（所有 input 相同）     vs     动态选择（按 input 选最相关 k 个）
FewShotPromptTemplate(examples=[...])    FewShotPromptTemplate(example_selector=...)
```

优势：示例库可以很大，每次只把最相关的几条放进 prompt，节省 token、提高准确率。

---

## 2. BaseExampleSelector

```python
class BaseExampleSelector(ABC):
    def select_examples(input_variables: dict) -> list[dict]: ...
    async def aselect_examples(input_variables: dict) -> list[dict]: ...
```

输入是当前 prompt 的变量 dict，输出是选中的示例 list（每项为 `{input_key: ..., output_key: ...}`）。

---

## 3. 内置 Selector

### 3.1 LengthBasedExampleSelector

按 prompt 剩余 token 预算选择尽可能多的示例：

```python
from langchain_core.example_selectors import LengthBasedExampleSelector
from langchain_core.prompts import PromptTemplate

example_prompt = PromptTemplate.from_template("Input: {input}\nOutput: {output}")

selector = LengthBasedExampleSelector(
    examples=examples,
    example_prompt=example_prompt,
    max_length=2048,  # 最大字符长度
)
```

### 3.2 SemanticSimilarityExampleSelector

用 embedding 语义相似度选示例：

```python
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    OpenAIEmbeddings(),
    InMemoryVectorStore,
    k=2,  # 选最相似的 2 个
)

selected = selector.select_examples({"input": "What is 2+2?"})
```

### 3.3 MaxMarginalRelevanceExampleSelector

MMR 选择：相关且多样，避免示例过于重复：

```python
from langchain_core.example_selectors import MaxMarginalRelevanceExampleSelector

selector = MaxMarginalRelevanceExampleSelector.from_examples(
    examples,
    embeddings,
    vectorstore_cls,
    k=3,
)
```

---

## 4. 与 Few-Shot Prompt 集成

### 文本 Few-Shot

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_core.example_selectors import SemanticSimilarityExampleSelector

example_prompt = PromptTemplate.from_template(
    "Word: {input}\nAntonym: {output}"
)

few_shot = FewShotPromptTemplate(
    example_selector=selector,
    example_prompt=example_prompt,
    prefix="Give the antonym:",
    suffix="Word: {input}\nAntonym:",
    input_variables=["input"],
)
```

### Chat Few-Shot

```python
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    example_selector=selector,
    example_prompt=example_prompt,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    few_shot,
    ("human", "{input}"),
])
```

---

## 5. 实战示例

### 动态 Few-Shot 分类

```python
examples = [
    {"text": "I love it!", "label": "positive"},
    {"text": "Terrible.", "label": "negative"},
    {"text": "It's okay.", "label": "neutral"},
    # ... 更多示例
]

selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    OpenAIEmbeddings(),
    InMemoryVectorStore,
    k=3,
)

few_shot = FewShotChatMessagePromptTemplate(
    example_selector=selector,
    example_prompt=ChatPromptTemplate.from_messages([
        ("human", "{text}"),
        ("ai", "{label}"),
    ]),
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify sentiment."),
    few_shot,
    ("human", "{text}"),
])
```

---

## 6. 最佳实践

- 示例库 **> 5 条** 时考虑动态选择
- **SemanticSimilarity** 适合语义相关示例
- **LengthBased** 适合 token 预算紧张
- **MMR** 避免选中过于相似的示例
- 示例 dict 的 key 必须与 `example_prompt` 变量一致
- 与 `Prompt.md` 中 Few-Shot 章节配合阅读

---

## 参考

- 源码：`libs/core/langchain_core/example_selectors/`
- 相关：`Prompt.md`、`Embeddings.md`
