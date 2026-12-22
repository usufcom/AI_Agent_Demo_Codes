# LCEL Chains and Prompt Templates

<cite>
**Referenced Files in This Document**
- [AI_Agent_with_Langchain.ipynb](file://AI_Agent_with_Langchain.ipynb)
- [README.md](file://README.md)
- [requirements.txt](file://requirements.txt)
</cite>

## Table of Contents
1. [Introduction](#introduction)
2. [Project Structure](#project-structure)
3. [Core Components](#core-components)
4. [Architecture Overview](#architecture-overview)
5. [Detailed Component Analysis](#detailed-component-analysis)
6. [Dependency Analysis](#dependency-analysis)
7. [Performance Considerations](#performance-considerations)
8. [Troubleshooting Guide](#troubleshooting-guide)
9. [Conclusion](#conclusion)

## Introduction
This document explains how to build LangChain Expression Language (LCEL) chains and prompt templates using ChatOpenRouter, with concrete examples from the notebook. It covers:
- The three-part structure for composing prompts, models, and parsers
- LCEL syntax with the pipe operator |
- Prompt template composition and parameter binding
- Input/output handling and chain execution patterns
- Comparison between LCEL-based workflows and traditional LangChain patterns

The goal is to help you create robust chains that combine prompts with language models, including retrieval-augmented generation (RAG).

## Project Structure
The project demonstrates three approaches to building AI applications:
- Native API calls without LangChain
- LangChain abstractions with LCEL chains, agents, and RAG
- Local GGUF inference and local embeddings

For this document, the focus is on the LangChain notebook that uses ChatOpenRouter and LCEL.

```mermaid
graph TB
A["Notebook: AI_Agent_with_Langchain.ipynb"] --> B["Part 1: Basics<br/>PromptTemplate + LLM + StrOutputParser"]
A --> C["Part 2: Agent<br/>@tool + create_agent"]
A --> D["Part 3: RAG<br/>Retriever + ChatPromptTemplate + LLM"]
B --> E["ChatOpenRouter via langchain-openrouter"]
D --> F["FAISS vector store"]
D --> G["Embeddings via OpenRouter-compatible OpenAIEmbeddings"]
```

**Diagram sources**
- [AI_Agent_with_Langchain.ipynb:100-150](file://AI_Agent_with_Langchain.ipynb#L100-L150)
- [AI_Agent_with_Langchain.ipynb:294-306](file://AI_Agent_with_Langchain.ipynb#L294-L306)
- [AI_Agent_with_Langchain.ipynb:345-412](file://AI_Agent_with_Langchain.ipynb#L345-L412)
- [AI_Agent_with_Langchain.ipynb:573-642](file://AI_Agent_with_Langchain.ipynb#L573-L642)
- [AI_Agent_with_Langchain.ipynb:676-735](file://AI_Agent_with_Langchain.ipynb#L676-L735)

**Section sources**
- [README.md:1-130](file://README.md#L1-L130)
- [AI_Agent_with_Langchain.ipynb:1-150](file://AI_Agent_with_Langchain.ipynb#L1-L150)

## Core Components
Key components used across the notebook:
- Chat model: ChatOpenRouter (via langchain-openrouter)
- Prompts: PromptTemplate and ChatPromptTemplate
- Parsers: StrOutputParser
- Agents: @tool decorator and create_agent
- Retrieval: FAISS vectorstore.as_retriever
- Embeddings: OpenAIEmbeddings configured to point at OpenRouter

These components are composed into LCEL chains using the pipe operator |.

**Section sources**
- [AI_Agent_with_Langchain.ipynb:100-150](file://AI_Agent_with_Langchain.ipynb#L100-L150)
- [AI_Agent_with_Langchain.ipynb:294-306](file://AI_Agent_with_Langchain.ipynb#L294-L306)
- [AI_Agent_with_Langchain.ipynb:345-412](file://AI_Agent_with_Langchain.ipynb#L345-L412)
- [AI_Agent_with_Langchain.ipynb:573-642](file://AI_Agent_with_Langchain.ipynb#L573-L642)
- [AI_Agent_with_Langchain.ipynb:676-735](file://AI_Agent_with_Langchain.ipynb#L676-L735)

## Architecture Overview
The notebook demonstrates a progressive architecture:
- Part 1: Simple LCEL chain (prompt → model → parser)
- Part 2: Agent with tools (LLM decides when to call functions)
- Part 3: RAG chain (retriever → context formatting → prompt → model → parser)

```mermaid
sequenceDiagram
participant U as "User"
participant CH as "LCEL Chain"
participant PT as "PromptTemplate/ChatPromptTemplate"
participant RET as "Retriever (FAISS)"
participant LLM as "ChatOpenRouter"
participant PAR as "StrOutputParser"
U->>CH : invoke(inputs)
alt Simple chain (Part 1)
CH->>PT : format(inputs)
PT-->>CH : formatted_prompt
CH->>LLM : generate(formatted_prompt)
LLM-->>CH : AIMessage
CH->>PAR : parse(AIMessage)
PAR-->>U : string answer
else RAG chain (Part 3)
CH->>RET : retrieve(question)
RET-->>CH : docs[]
CH->>PT : format(context=joined(docs), question)
PT-->>CH : chat messages
CH->>LLM : generate(messages)
LLM-->>CH : AIMessage
CH->>PAR : parse(AIMessage)
PAR-->>U : grounded answer
end
```

**Diagram sources**
- [AI_Agent_with_Langchain.ipynb:294-306](file://AI_Agent_with_Langchain.ipynb#L294-L306)
- [AI_Agent_with_Langchain.ipynb:676-735](file://AI_Agent_with_Langchain.ipynb#L676-L735)

## Detailed Component Analysis

### Part 1: Basic LCEL Chain with PromptTemplate
- Create a PromptTemplate with placeholders like {year}
- Build an LCEL chain: prompt_template | llm | StrOutputParser()
- Invoke the chain with a dict of parameters; data flows left to right

```mermaid
flowchart TD
Start(["Invoke chain({'year': '2026'})"]) --> Fill["PromptTemplate fills {year}"]
Fill --> Call["llm.invoke(prompt)"]
Call --> Parse["StrOutputParser extracts text"]
Parse --> End(["Return string response"])
```

**Diagram sources**
- [AI_Agent_with_Langchain.ipynb:294-306](file://AI_Agent_with_Langchain.ipynb#L294-L306)

**Section sources**
- [AI_Agent_with_Langchain.ipynb:227-306](file://AI_Agent_with_Langchain.ipynb#L227-L306)

### Part 2: Agent with Tools (@tool + create_agent)
- Define Python functions with @tool; schemas are auto-generated
- Use create_agent(model=llm, tools=[...]) to handle tool-calling loop
- Invoke agent with {"messages": [{"role": "user", "content": "..."}]}
- Inspect tool_calls in result["messages"] for transparency

```mermaid
sequenceDiagram
participant U as "User"
participant AG as "create_agent()"
participant LLM as "ChatOpenRouter"
participant FN as "@tool functions"
U->>AG : invoke({"messages" : [...]})
AG->>LLM : send messages with tools
LLM-->>AG : decide tool call?
alt Tool needed
AG->>FN : execute function(args)
FN-->>AG : result
AG->>LLM : continue with tool result
else No tool
LLM-->>AG : final answer
end
AG-->>U : final message content
```

**Diagram sources**
- [AI_Agent_with_Langchain.ipynb:345-412](file://AI_Agent_with_Langchain.ipynb#L345-L412)

**Section sources**
- [AI_Agent_with_Langchain.ipynb:314-412](file://AI_Agent_with_Langchain.ipynb#L314-L412)

### Part 3: RAG with LCEL Chain
- Load documents, split into chunks, embed, and save to FAISS
- Build retriever with search_kwargs={"k": 5}
- Compose a RAG chain:
  - Map inputs: {"context": retriever | format_docs, "question": RunnablePassthrough()}
  - Pass through ChatPromptTemplate
  - Send to llm
  - Parse with StrOutputParser()

```mermaid
flowchart TD
Q["Question"] --> R["Retriever.search(k=5)"]
R --> J["format_docs(docs) -> context"]
J --> P["ChatPromptTemplate(context, question)"]
P --> M["ChatOpenRouter.generate(messages)"]
M --> O["StrOutputParser()"]
O --> A["Answer"]
```

**Diagram sources**
- [AI_Agent_with_Langchain.ipynb:573-642](file://AI_Agent_with_Langchain.ipynb#L573-L642)
- [AI_Agent_with_Langchain.ipynb:676-735](file://AI_Agent_with_Langchain.ipynb#L676-L735)

**Section sources**
- [AI_Agent_with_Langchain.ipynb:540-642](file://AI_Agent_with_Langchain.ipynb#L540-L642)
- [AI_Agent_with_Langchain.ipynb:658-735](file://AI_Agent_with_Langchain.ipynb#L658-L735)

### Conceptual Overview
- LCEL makes it easy to compose steps declaratively with |
- Prompt templates centralize instruction text and variables
- Parsers normalize outputs to strings or structured formats
- Retrievers inject external knowledge into prompts for grounded answers

[No sources needed since this section doesn't analyze specific source files]

## Dependency Analysis
The notebook depends on:
- langchain, langchain-core
- langchain-openrouter (ChatOpenRouter)
- langchain-community (document loaders, FAISS)
- langchain-text-splitters
- langchain-openai (OpenAIEmbeddings pointed at OpenRouter)
- faiss-cpu, pypdf

```mermaid
graph LR
subgraph "LangChain Ecosystem"
LC["langchain / langchain-core"]
LCO["langchain-openrouter"]
LCC["langchain-community"]
LTS["langchain-text-splitters"]
LOA["langchain-openai"]
end
subgraph "Vector & PDF"
FAISS["faiss-cpu"]
PYPDF["pypdf"]
end
LCO --> LC
LCC --> LC
LTS --> LC
LOA --> LC
LCC --> FAISS
LCC --> PYPDF
```

**Diagram sources**
- [requirements.txt:30-49](file://requirements.txt#L30-L49)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Performance Considerations
- Chunk size and overlap affect retrieval quality and token usage; the notebook uses 500 tokens and 50 overlap
- Retriever k controls how many chunks are injected; larger k increases context length and latency
- Temperature influences creativity vs determinism; lower values produce more focused responses
- Embedding and FAISS operations can be cached by saving/loading the index to disk

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and remedies:
- API key errors: ensure OPENROUTER_API_KEY is set in .env and matches expected variable names
- Import errors: install dependencies from requirements.txt
- Function calling limitations: some free models have limited support; try switching models
- Vector store creation failures: verify documents exist in docs/ and are readable; confirm supported formats

**Section sources**
- [README.md:438-472](file://README.md#L438-L472)
- [AI_Agent_with_Langchain.ipynb:100-150](file://AI_Agent_with_Langchain.ipynb#L100-L150)

## Conclusion
LCEL provides a clear, composable way to build AI workflows:
- Use PromptTemplate or ChatPromptTemplate to manage instructions and variables
- Connect steps with | to form pipelines: prompt → model → parser
- For RAG, add a retriever step to inject relevant context before prompting
- Prefer LCEL for production apps and complex workflows; use native API calls for minimal dependencies and learning fundamentals

[No sources needed since this section summarizes without analyzing specific files]