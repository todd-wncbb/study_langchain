# LangChain Output Parser 详解

> 本文档介绍 LangChain 中 Output Parser（输出解析器）的设计与用法。
> 源码位于 `langchain-core` 的 `langchain_core.output_parsers` 模块。

---

## 目录

- [1. 概述](#1-概述)
- [2. 与 structured output 的关系](#2-与-structured-output-的关系)
- [3. 核心类型](#3-核心类型)
- [4. 常用 Parser](#4-常用-parser)
- [5. 与 LCEL 集成](#5-与-lcel-集成)
- [6. 流式解析](#6-流式解析)
- [7. 实战示例](#7-实战示例)
- [8. 最佳实践](#8-最佳实践)

---

## 1. 概述

**Output Parser** 将 LLM 的原始输出（`AIMessage` / `str`）转换为结构化数据。

```
LLM → AIMessage("```json\n{...}\n```") → OutputParser → dict / Pydantic / list
```

Output Parser 也是 **Runnable**，可接在 LCEL 链末尾：

```python
chain = prompt | llm | parser
```

---

## 2. 与 structured output 的关系

| 方式 | 适用场景 |
|------|----------|
| `llm.with_structured_output(schema)` | 模型原生支持 structured output（**推荐**） |
| Output Parser | 模型不支持、需额外校验、或解析非 JSON 格式 |

现代模型（GPT-4o、Claude 等）优先用 `with_structured_output`；Output Parser 仍适用于 legacy 模型和特殊格式（XML、Markdown 列表等）。

---

## 3. 核心类型

```
RunnableSerializable
└── BaseOutputParser[T]
    ├── BaseGenerationOutputParser[T]
    ├── BaseTransformOutputParser[T]        # 支持流式增量解析
    └── BaseCumulativeTransformOutputParser # 累积型流式解析
```

核心方法：

| 方法 | 说明 |
|------|------|
| `invoke(message)` | 解析单条 LLM 输出 |
| `parse(text)` | 解析字符串 |
| `parse_result(generations)` | 解析 Generation 列表 |

---

## 4. 常用 Parser

### 4.1 StrOutputParser — 提取文本

最常用，从 `AIMessage` 取 `content` 字符串：

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()
parser.invoke(AIMessage(content="Hello"))  # "Hello"

# LCEL
chain = prompt | llm | StrOutputParser()
```

### 4.2 JsonOutputParser — JSON 解析

```python
from langchain_core.output_parsers import JsonOutputParser

parser = JsonOutputParser()
parser.invoke(AIMessage(content='{"name": "Alice", "age": 30}'))
# → {"name": "Alice", "age": 30}
```

配合 Pydantic schema 注入 format instructions：

```python
from pydantic import BaseModel, Field

class Person(BaseModel):
    name: str = Field(description="Person name")
    age: int = Field(description="Person age")

parser = JsonOutputParser(pydantic_object=Person)
format_instructions = parser.get_format_instructions()

prompt = ChatPromptTemplate.from_template(
    "Extract person info.\n{format_instructions}\n\n{text}"
).partial(format_instructions=format_instructions)
```

### 4.3 PydanticOutputParser — 直接返回 Pydantic

```python
from langchain_core.output_parsers import PydanticOutputParser

parser = PydanticOutputParser(pydantic_object=Person)
result = parser.invoke(AIMessage(content='{"name": "Bob", "age": 25}'))
# → Person(name="Bob", age=25)
```

### 4.4 列表 Parser

```python
from langchain_core.output_parsers import (
    CommaSeparatedListOutputParser,
    NumberedListOutputParser,
    MarkdownListOutputParser,
)

CommaSeparatedListOutputParser().parse("a, b, c")       # ["a", "b", "c"]
NumberedListOutputParser().parse("1. first\n2. second") # ["first", "second"]
```

### 4.5 XMLOutputParser

```python
from langchain_core.output_parsers import XMLOutputParser

parser = XMLOutputParser()
parser.parse("<root><item>value</item></root>")
```

### 4.6 Tool 相关 Parser

从 `AIMessage.tool_calls` 解析：

```python
from langchain_core.output_parsers.openai_tools import (
    JsonOutputToolsParser,
    PydanticToolsParser,
)

JsonOutputToolsParser().invoke(ai_message_with_tool_calls)
PydanticToolsParser(tools=[MyToolSchema]).invoke(ai_message)
```

---

## 5. 与 LCEL 集成

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

parser = JsonOutputParser(pydantic_object=Person)

chain = (
    ChatPromptTemplate.from_template(
        "Extract info.\n{format_instructions}\n\n{input}"
    ).partial(format_instructions=parser.get_format_instructions())
    | ChatOpenAI(model="gpt-4o")
    | parser
)

chain.invoke({"input": "Alice is 30 years old"})
```

---

## 6. 流式解析

`BaseTransformOutputParser` 支持流式增量解析：

```python
from langchain_core.output_parsers import JsonOutputParser

parser = JsonOutputParser()

for chunk in (prompt | llm | parser).stream({"input": "..."}):
    print(chunk)  # 部分 JSON 对象
```

---

## 7. 实战示例

### 简单 QA 链

```python
chain = (
    ChatPromptTemplate.from_template("Answer: {question}")
    | ChatOpenAI(model="gpt-4o")
    | StrOutputParser()
)
```

### JSON 提取（无 native structured output）

```python
parser = JsonOutputParser(pydantic_object=Person)
chain = (
    prompt.partial(format_instructions=parser.get_format_instructions())
    | llm
    | parser
)
```

---

## 8. 最佳实践

- **优先** `with_structured_output`，Parser 作补充
- **`StrOutputParser`** 是 LCEL 链末尾最常见组件
- JSON Parser 配合 **`get_format_instructions()`** 写入 prompt
- 解析失败时考虑 **`with_retry`** 或 fallback
- 自定义 Parser 继承 `BaseOutputParser`，实现 `parse()`

---

## 参考

- 源码：`libs/core/langchain_core/output_parsers/`
- 相关：`LanguageModels.md`、`Prompt.md`、`Runnable.md`
