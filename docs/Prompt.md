# LangChain Prompt 详解

> 本文档介绍 LangChain 中 Prompt（提示词模板）的设计思想、核心类型与常见用法。
> 源码位于 `langchain-core` 包的 `langchain_core.prompts` 模块。

---

## 目录

- [1. 什么是 Prompt](#1-什么是-prompt)
- [2. 核心概念](#2-核心概念)
- [3. PromptTemplate — 文本补全模型](#3-prompttemplate--文本补全模型)
- [4. ChatPromptTemplate — 对话模型](#4-chatprompttemplate--对话模型)
- [5. MessagesPlaceholder — 对话历史占位](#5-messagesplaceholder--对话历史占位)
- [6. Few-Shot Prompt — 少样本示例](#6-few-shot-prompt--少样本示例)
- [7. StructuredPrompt — 结构化输出](#7-structuredprompt--结构化输出)
- [8. 其他 Prompt 类型](#8-其他-prompt-类型)
- [9. 模板格式与变量](#9-模板格式与变量)
- [10. partial 与预填充变量](#10-partial-与预填充变量)
- [11. 与 Runnable / LCEL 集成](#11-与-runnable--lcel-集成)
- [12. 序列化与加载](#12-序列化与加载)
- [13. 完整实战示例](#13-完整实战示例)
- [14. 类型体系总览](#14-类型体系总览)
- [15. 最佳实践](#15-最佳实践)

---

## 1. 什么是 Prompt

在 LangChain 中，**Prompt（提示词模板）** 是将用户输入变量格式化为模型可接受输入的组件。

```
变量 dict → PromptTemplate → PromptValue → LLM
```

与直接拼接字符串不同，Prompt 模板具备以下能力：

| 能力 | 说明 |
|------|------|
| **变量管理** | 自动识别 `{variable}`，校验必填变量 |
| **多消息格式** | 支持 system / human / ai 等角色消息 |
| **Runnable 接口** | 实现 `invoke` / `batch` / `stream`，可参与 LCEL 链 |
| **可序列化** | 支持 JSON/YAML 持久化与加载 |
| **类型推断** | 自动生成 `input_schema`，供 API 和 UI 使用 |

**Prompt 是 LLM 链路的起点**：几乎所有 LangChain 应用都会用到 `PromptTemplate` 或 `ChatPromptTemplate`。

---

## 2. 核心概念

### 2.1 BasePromptTemplate

所有 Prompt 模板的基类，继承自 `RunnableSerializable[dict, PromptValue]`：

```python
class BasePromptTemplate(RunnableSerializable[dict, PromptValue], ABC):
    input_variables: list[str]       # 必填变量名
    optional_variables: list[str]    # 可选变量名（如 MessagesPlaceholder）
    partial_variables: dict          # 预填充变量
    input_types: dict[str, Any]      # 变量类型（默认 str）
    output_parser: BaseOutputParser  # 可选的输出解析器
```

核心方法：

| 方法 | 说明 |
|------|------|
| `invoke(input)` | Runnable 调用，返回 `PromptValue` |
| `format(**kwargs)` | 格式化为字符串或消息列表 |
| `format_prompt(**kwargs)` | 格式化为 `PromptValue` |
| `partial(**kwargs)` | 预填充部分变量，返回新模板 |

### 2.2 PromptValue — 格式化后的中间结果

`invoke()` 的返回值是 `PromptValue`，而非原始字符串。它是连接 Prompt 与 LLM 的桥梁：

| 类型 | 说明 | 适用模型 |
|------|------|----------|
| `StringPromptValue` | 纯文本 | 文本补全模型（BaseLLM） |
| `ChatPromptValue` | 消息列表 `list[BaseMessage]` | 对话模型（BaseChatModel） |
| `ImagePromptValue` | 图片 URL 结构 | 多模态模型 |

`PromptValue` 提供统一转换：

```python
prompt_value = prompt.invoke({"topic": "AI"})
prompt_value.to_string()    # 转为字符串
prompt_value.to_messages()  # 转为 list[BaseMessage]
```

LLM 的 `invoke` 接受 `PromptValue`，内部自动调用 `to_messages()` 或 `to_string()`。

### 2.3 input_variables 与模板变量

模板中的 `{variable_name}` 会被自动识别为输入变量：

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template("Tell me about {topic}")
print(prompt.input_variables)  # ['topic']
```

**注意**：若 `{name}` 是字面量而非变量，需用双花括号转义：

```python
# 错误：name 会被当作变量
template = "Use {{ and }} for JSON"

# 正确写法
template = "Use {{ and }} for JSON"  # f-string 格式下 {{ → {
# 或
PromptTemplate.from_template("Use {{name}} in output")  # 输出: Use {name} in output
```

---

## 3. PromptTemplate — 文本补全模型

`PromptTemplate` 用于**文本补全类模型**（如 `OpenAI` 的 completion API），输出为单个字符串。

### 3.1 创建方式

```python
from langchain_core.prompts import PromptTemplate

# 推荐：from_template 自动推断 input_variables
prompt = PromptTemplate.from_template(
    "Write a {length} summary about {topic}."
)

# 显式构造
prompt = PromptTemplate(
    input_variables=["topic", "length"],
    template="Write a {length} summary about {topic}.",
)
```

### 3.2 格式化与调用

```python
# format 返回 str
text = prompt.format(topic="LangChain", length="short")
# → "Write a short summary about LangChain."

# invoke 返回 PromptValue（Runnable 方式）
prompt_value = prompt.invoke({"topic": "LangChain", "length": "short"})
# → StringPromptValue(text="Write a short summary about LangChain.")
```

### 3.3 单变量简写

当模板只有一个变量时，`invoke` 可直接传入非 dict 值：

```python
prompt = PromptTemplate.from_template("{question}")
prompt.invoke("What is AI?")
# 等价于 prompt.invoke({"question": "What is AI?"})
```

---

## 4. ChatPromptTemplate — 对话模型

`ChatPromptTemplate` 是**最常用**的 Prompt 类型，用于 Chat 模型（如 GPT-4o、Claude），输出为 `list[BaseMessage]`。

### 4.1 消息类型速查

| 简写 | 类 | 对应 Message |
|------|-----|--------------|
| `"system"` | `SystemMessagePromptTemplate` | `SystemMessage` |
| `"human"` | `HumanMessagePromptTemplate` | `HumanMessage` |
| `"ai"` | `AIMessagePromptTemplate` | `AIMessage` |
| `"placeholder"` | `MessagesPlaceholder` | 动态消息列表 |

### 4.2 基本用法

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant named {name}."),
    ("human", "Hello!"),
    ("ai", "Hi there! How can I help?"),
    ("human", "{user_input}"),
])

result = prompt.invoke({
    "name": "Alice",
    "user_input": "What is LangChain?",
})
# → ChatPromptValue(messages=[
#     SystemMessage(content="You are a helpful assistant named Alice."),
#     HumanMessage(content="Hello!"),
#     AIMessage(content="Hi there! How can I help?"),
#     HumanMessage(content="What is LangChain?"),
# ])
```

### 4.3 支持的 messages 格式

`from_messages` 接受多种消息表示形式：

```python
from langchain_core.messages import SystemMessage

ChatPromptTemplate.from_messages([
    # 1. 元组简写（最常用）
    ("system", "You are a {role}."),
    ("human", "{question}"),

    # 2. 直接传入 BaseMessage 实例
    SystemMessage(content="Fixed system message"),

    # 3. MessagePromptTemplate 实例
    SystemMessagePromptTemplate.from_template("You are a {role}."),

    # 4. 字符串简写（等价于 human 消息）
    "{question}",

    # 5. 嵌套 ChatPromptTemplate / FewShotChatMessagePromptTemplate
    few_shot_prompt,
])
```

### 4.4 from_template 快捷方式

单条 human 消息时可用：

```python
prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
# 等价于 from_messages([("human", "Tell me about {topic}")])
```

### 4.5 多模态消息（文本 + 图片）

`HumanMessagePromptTemplate` 支持图文混合：

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a vision assistant."),
    ("human", [
        {"type": "text", "text": "What's in this image?"},
        {"type": "image_url", "image_url": {"url": "{image_url}"}},
    ]),
])

result = prompt.invoke({"image_url": "https://example.com/cat.png"})
```

---

## 5. MessagesPlaceholder — 对话历史占位

`MessagesPlaceholder` 用于在模板中**动态插入一组消息**，典型场景是多轮对话历史。

### 5.1 基本用法

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),   # 插入历史消息
    ("human", "{question}"),
])

result = prompt.invoke({
    "history": [
        ("human", "what's 5 + 2"),
        ("ai", "5 + 2 is 7"),
    ],
    "question": "now multiply that by 4",
})
# → messages: [SystemMessage, HumanMessage("5+2"), AIMessage("7"), HumanMessage("×4")]
```

### 5.2 元组简写

```python
# ("placeholder", "{history}") 等价于 MessagesPlaceholder("history")
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful."),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])
```

### 5.3 常用参数

| 参数 | 说明 |
|------|------|
| `optional=True` | 未传入时不报错，返回空列表 |
| `n_messages=N` | 只取最后 N 条消息（控制 context 长度） |

```python
# 可选历史
MessagesPlaceholder("history", optional=True)

# 只保留最近 5 条
MessagesPlaceholder("history", n_messages=5)
```

### 5.4 与 RunnableWithMessageHistory 配合

生产环境中，通常不手动传 `history`，而是用 `RunnableWithMessageHistory` 自动管理：

```python
from langchain_core.runnables.history import RunnableWithMessageHistory

chain_with_history = RunnableWithMessageHistory(
    prompt | llm,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history",
)
```

---

## 6. Few-Shot Prompt — 少样本示例

Few-Shot 通过在 Prompt 中嵌入示例，引导模型按期望格式输出。

### 6.1 FewShotPromptTemplate（文本模型）

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

examples = [
    {"word": "happy", "antonym": "sad"},
    {"word": "tall", "antonym": "short"},
]

example_prompt = PromptTemplate.from_template(
    "Word: {word}\nAntonym: {antonym}"
)

few_shot = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="Give the antonym of every word:",
    suffix="Word: {input}\nAntonym:",
    input_variables=["input"],
)

few_shot.format(input="big")
# → Give the antonym of every word:
#
#   Word: happy
#   Antonym: sad
#
#   Word: tall
#   Antonym: short
#
#   Word: big
#   Antonym:
```

结构：`prefix + examples + suffix`，示例之间用 `example_separator`（默认 `\n\n`）分隔。

### 6.2 FewShotChatMessagePromptTemplate（对话模型）

更适合 Chat 模型，示例以消息对形式嵌入：

```python
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)

examples = [
    {"input": "2+2", "output": "4"},
    {"input": "2+3", "output": "5"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "What is {input}?"),
    ("ai", "{output}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful math assistant."),
    few_shot,
    ("human", "{input}"),
])

final_prompt.format_messages(input="What is 4+4?")
```

生成的对话结构：

```
System: You are a helpful math assistant.
Human: What is 2+2?
AI: 4
Human: What is 2+3?
AI: 5
Human: What is 4+4?
```

### 6.3 动态示例选择

示例不必固定，可通过 `example_selector` 按语义相似度动态选取：

```python
from langchain_core.prompts import SemanticSimilarityExampleSelector
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

example_selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    OpenAIEmbeddings(),
    Chroma,
    k=2,  # 选最相似的 2 个示例
)

few_shot = FewShotChatMessagePromptTemplate(
    example_selector=example_selector,
    example_prompt=example_prompt,
)
```

---

## 7. StructuredPrompt — 结构化输出

`StructuredPrompt`（beta）在 `ChatPromptTemplate` 基础上绑定输出 schema，与 LLM 的 `with_structured_output` 无缝衔接：

```python
from pydantic import BaseModel, Field
from langchain_core.prompts import StructuredPrompt
from langchain_openai import ChatOpenAI

class MovieReview(BaseModel):
    title: str = Field(description="电影名称")
    rating: int = Field(description="评分 1-10")
    summary: str = Field(description="一句话评价")

prompt = StructuredPrompt.from_messages_and_schema(
    [("human", "Review the movie: {movie}")],
    MovieReview,
)

chain = prompt | ChatOpenAI(model="gpt-4o")
# StructuredPrompt 的 pipe/__or__ 会自动调用 with_structured_output(schema)

result = chain.invoke({"movie": "Inception"})
# → MovieReview(title="Inception", rating=9, summary="...")
```

与普通 `ChatPromptTemplate | llm.with_structured_output(schema)` 等价，但把 schema 绑定在 Prompt 层，便于复用和序列化。

---

## 8. 其他 Prompt 类型

### 8.1 DictPromptTemplate

对嵌套 dict 结构做模板填充，适合 API payload 或复杂 JSON 结构：

```python
from langchain_core.prompts import DictPromptTemplate

prompt = DictPromptTemplate(
    template={
        "type": "text",
        "text": "Hello {name}",
        "metadata": {"source": "{source}"},
    },
    template_format="f-string",
)

prompt.format(name="Alice", source="docs")
# → {"type": "text", "text": "Hello Alice", "metadata": {"source": "docs"}}
```

### 8.2 ImagePromptTemplate

为多模态模型生成图片 URL 结构：

```python
from langchain_core.prompts import ImagePromptTemplate

prompt = ImagePromptTemplate(
    input_variables=["image_id"],
    template={"url": "https://example.com/{image_id}.png", "detail": "high"},
)

prompt.format(image_id="cat")
# → {"url": "https://example.com/cat.png", "detail": "high"}
```

### 8.3 format_document — 文档格式化辅助

将 `Document` 对象格式化为字符串，常用于 RAG：

```python
from langchain_core.prompts import format_document
from langchain_core.prompts import PromptTemplate

doc_prompt = PromptTemplate.from_template("{page_content}\nSource: {source}")
formatted = format_document(doc, doc_prompt)
```

---

## 9. 模板格式与变量

LangChain 支持三种模板格式（`template_format` 参数）：

| 格式 | 语法 | 适用场景 |
|------|------|----------|
| `f-string`（默认） | `{variable}` | 最常用，简单安全 |
| `mustache` | `{{variable}}` | 与 Mustache 模板兼容 |
| `jinja2` | `{{ variable }}` + 逻辑 | 复杂条件/循环（注意安全） |

### f-string（推荐）

```python
PromptTemplate.from_template("Hello {name}, you are {age} years old.")
```

### jinja2

```python
PromptTemplate.from_template(
    "{% if name %}Hello {{ name }}{% else %}Hello stranger{% endif %}",
    template_format="jinja2",
)
```

> **安全警告**：jinja2 模板可能执行任意 Python 代码。切勿使用来自不可信来源的 jinja2 模板。优先使用 `f-string`。

### 自动推断变量

`from_template` 会自动扫描模板并设置 `input_variables`：

```python
from langchain_core.prompts import get_template_variables

get_template_variables("Hello {name}, {greeting}!", "f-string")
# → ['name', 'greeting']
```

---

## 10. partial 与预填充变量

`partial()` 用于**预填充部分变量**，减少每次调用时需要传入的参数：

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "Tell me a {adjective} joke about {topic}."
)

# 预填充 adjective
partial_prompt = prompt.partial(adjective="funny")

# 调用时只需传 topic
partial_prompt.format(topic="programming")
# → "Tell me a funny joke about programming."
```

也支持传入 callable，在每次 format 时动态计算：

```python
from datetime import datetime

prompt = PromptTemplate.from_template("Today is {date}. {question}")
partial_prompt = prompt.partial(date=lambda: datetime.now().strftime("%Y-%m-%d"))

partial_prompt.format(question="What's the weather?")
```

创建时也可直接指定：

```python
PromptTemplate.from_template(
    "Tell me a {adjective} joke about {topic}.",
    partial_variables={"adjective": "funny"},
)
```

---

## 11. 与 Runnable / LCEL 集成

所有 Prompt 模板都是 `Runnable`，可直接参与 LCEL 链：

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

chain = (
    ChatPromptTemplate.from_template("Summarize: {text}")
    | ChatOpenAI(model="gpt-4o")
    | StrOutputParser()
)

chain.invoke({"text": "LangChain is a framework for LLM applications."})
```

数据流：

```
{"text": "..."}
      ↓ ChatPromptTemplate.invoke
ChatPromptValue(messages=[HumanMessage("Summarize: ...")])
      ↓ ChatOpenAI.invoke
AIMessage(content="...")
      ↓ StrOutputParser.invoke
"LangChain is a framework..."
```

### input_schema 自动推断

```python
chain = ChatPromptTemplate.from_template("Tell me about {topic}") | llm

print(chain.input_schema.model_json_schema())
# → {"properties": {"topic": {"type": "string"}}, "required": ["topic"]}
```

可用于 API 参数校验、前端表单生成、LangServe 部署。

---

## 12. 序列化与加载

Prompt 模板支持 JSON/YAML 持久化，便于版本管理和共享。

### 保存与加载

```python
from langchain_core.load import dumpd, load

# 序列化为 dict
prompt_dict = dumpd(prompt)

# 从 dict 反序列化
loaded_prompt = load(prompt_dict)
```

传统方式（已 deprecated，将在 2.0 移除）：

```python
# 保存到 YAML
prompt.save("my_prompt.yaml")

# 从文件加载
from langchain_core.prompts import load_prompt
prompt = load_prompt("my_prompt.yaml")
```

### YAML 示例

```yaml
_type: prompt
input_variables:
  - topic
  - length
template: "Write a {length} summary about {topic}."
template_format: f-string
```

Chat Prompt 的 YAML 结构类似，messages 字段列出各消息模板。

---

## 13. 完整实战示例

### 13.1 基础问答链

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {domain} expert. Answer concisely."),
    ("human", "{question}"),
])

chain = prompt | ChatOpenAI(model="gpt-4o") | StrOutputParser()

answer = chain.invoke({
    "domain": "Python",
    "question": "What is a decorator?",
})
```

### 13.2 带历史的对话

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history", n_messages=10),
    ("human", "{input}"),
])

# 手动传入历史
chain = prompt | llm | StrOutputParser()
chain.invoke({
    "history": [
        ("human", "My name is Bob"),
        ("ai", "Nice to meet you, Bob!"),
    ],
    "input": "What's my name?",
})
```

### 13.3 RAG Prompt

```python
from langchain_core.prompts import ChatPromptTemplate

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. Answer based on the context below.
If you don't know, say so.

Context:
{context}"""),
    ("human", "{question}"),
])

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)
```

### 13.4 Few-Shot 分类

```python
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)

examples = [
    {"text": "I love this product!", "label": "positive"},
    {"text": "Terrible experience.", "label": "negative"},
    {"text": "It's okay, nothing special.", "label": "neutral"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{text}"),
    ("ai", "{label}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

classify_prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify the sentiment as positive, negative, or neutral."),
    few_shot,
    ("human", "{text}"),
])

chain = classify_prompt | llm | StrOutputParser()
chain.invoke({"text": "Best purchase ever!"})
```

---

## 14. 类型体系总览

```
RunnableSerializable[dict, PromptValue]
└── BasePromptTemplate                    # 所有 Prompt 基类
    ├── StringPromptTemplate              # 输出 str / StringPromptValue
    │   ├── PromptTemplate                # 文本补全模板 ★
    │   ├── FewShotPromptTemplate         # 文本 Few-Shot
    │   └── FewShotPromptWithTemplates    # 带独立模板的 Few-Shot
    ├── BaseChatPromptTemplate            # 输出 list[BaseMessage] / ChatPromptValue
    │   ├── ChatPromptTemplate            # 对话模板 ★★★ 最常用
    │   ├── StructuredPrompt              # 绑定 schema 的对话模板
    │   └── FewShotChatMessagePromptTemplate  # 对话 Few-Shot
    └── ImagePromptTemplate               # 图片 URL 模板

BaseMessagePromptTemplate                 # 单条消息的模板
├── SystemMessagePromptTemplate
├── HumanMessagePromptTemplate
├── AIMessagePromptTemplate
├── ChatMessagePromptTemplate
└── MessagesPlaceholder                   # 动态消息列表占位 ★★

DictPromptTemplate                        # dict 结构模板（独立，非 BasePromptTemplate 子类）

PromptValue（输出类型，非 Prompt 模板）
├── StringPromptValue
├── ChatPromptValue
└── ImagePromptValue
```

---

## 15. 最佳实践

### 优先使用 ChatPromptTemplate

现代 LLM 几乎都是 Chat 模型，优先用 `ChatPromptTemplate.from_messages` 而非 `PromptTemplate`：

```python
# ✅ 推荐
ChatPromptTemplate.from_messages([
    ("system", "You are helpful."),
    ("human", "{question}"),
])

# ❌ 除非明确使用 completion 模型
PromptTemplate.from_template("{question}")
```

### 用 from_template / from_messages 而非手动指定 input_variables

```python
# ✅ 自动推断变量
PromptTemplate.from_template("Hello {name}")

# ❌ 容易与 template 不一致
PromptTemplate(input_variables=["name"], template="Hello {name}")
```

### System Prompt 与 User Input 分离

```python
ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Follow these rules: ..."),  # 固定指令
    ("human", "{user_input}"),                                  # 用户输入
])
```

便于单独修改 system 指令，也利于 prompt injection 防护。

### 控制历史长度

```python
MessagesPlaceholder("history", n_messages=10)  # 限制 token 消耗
```

### 用 partial 固定不变的部分

```python
base_prompt = ChatPromptTemplate.from_messages([...])
prod_prompt = base_prompt.partial(company_name="Acme Corp")
```

### 优先 f-string，慎用 jinja2

除非需要条件/循环逻辑，否则使用默认的 `f-string` 格式，更安全、更简单。

### Prompt 与 Chain 分离

把 Prompt 定义为独立变量，便于测试、版本管理和 A/B 对比：

```python
QA_PROMPT = ChatPromptTemplate.from_messages([...])
qa_chain = QA_PROMPT | llm | parser
```

---

## 参考

- 源码：`libs/core/langchain_core/prompts/`
- PromptValue：`libs/core/langchain_core/prompt_values.py`
- 官方文档：[Prompt Templates](https://docs.langchain.com/oss/python/langchain/prompts)
- 与 Runnable 的关系：参见同目录下的 `Runnable.md`
