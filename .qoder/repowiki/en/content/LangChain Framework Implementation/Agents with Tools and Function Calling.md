# Agents with Tools and Function Calling

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [requirements.txt](file://requirements.txt)
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
- [AI_Agent_with_Langchain.ipynb](file://AI_Agent_with_Langchain.ipynb)
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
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
This document explains how to create agents with tools using LangChain’s @tool decorator and automatic function schema generation, based on the project’s notebooks and supporting modules. It covers:
- Defining custom tools with Python functions and docstrings
- Registering tools with an agent via create_agent
- Automatic tool selection, parameter validation, and error handling by the framework
- Comparing the native function calling approach (manual JSON schemas and two-step API loop) with LangChain’s abstraction
- Examples including calculator, time retrieval, text processing, and guidance for adding weather or other utility tools

The repository demonstrates both a native OpenRouter-based implementation and a LangChain-based implementation that uses ChatOpenRouter, LCEL chains, and agents with tools.

**Section sources**
- [README.md:1-130](file://README.md#L1-L130)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Project Structure
The project contains three main notebooks and two supporting Python modules:
- Native API notebook: direct HTTP calls to OpenRouter, manual tool schemas, and a two-step tool loop
- LangChain notebook: ChatOpenRouter, LCEL chains, and agents with tools via @tool and create_agent
- Supporting RAG modules: VectorStore_v2.py and querykb_v2.py for document processing and similarity search

```mermaid
graph TB
subgraph "Notebooks"
A["AI_Agent_With _DirectAPI.ipynb"]
B["AI_Agent_with_Langchain.ipynb"]
end
subgraph "RAG Modules"
C["VectorStore_v2.py"]
D["querykb_v2.py"]
end
E["README.md"]
F["requirements.txt"]
A --> E
B --> E
A --> C
A --> D
B --> F
```

**Diagram sources**
- [README.md:1-130](file://README.md#L1-L130)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

**Section sources**
- [README.md:1-130](file://README.md#L1-L130)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Core Components
- Native function calling:
  - Define Python functions as tools
  - Manually construct OpenRouter-compatible JSON schemas for each tool
  - Implement a two-step loop: ask model if it needs a tool; execute tool; send results back to model for final response
- LangChain agent with tools:
  - Wrap Python functions with @tool decorator; LangChain auto-generates schemas from function signatures and docstrings
  - Use create_agent(model=..., tools=[...]) to build an agent that handles tool selection, execution, and response synthesis
  - Invoke agent with messages; inspect tool_calls and final assistant content

Key differences:
- Schema management: hand-written JSON vs auto-generated from @tool
- Tool loop: manual two-step API calls vs create_agent() orchestrating decide → call → respond
- Error handling: explicit checks in native code vs framework-managed retries and structured tool errors

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:114-429](file://AI_Agent_With _DirectAPI.ipynb#L114-L429)
- [AI_Agent_with_Langchain.ipynb:319-416](file://AI_Agent_with_Langchain.ipynb#L319-L416)

## Architecture Overview
The system supports two parallel approaches to function calling:

```mermaid
sequenceDiagram
participant User as "User"
participant Native as "Native Agent Loop"
participant LLM as "LLM (OpenRouter)"
participant Tools as "Python Tools"
User->>Native : "Query"
Native->>LLM : "Send messages + tools schemas"
alt Model requests tool call
LLM-->>Native : "tool_calls"
Native->>Tools : "Execute function(args)"
Tools-->>Native : "Result"
Native->>LLM : "Send tool result"
LLM-->>Native : "Final answer"
Native-->>User : "Response"
else No tool call
LLM-->>Native : "Content"
Native-->>User : "Response"
end
```

LangChain variant:

```mermaid
sequenceDiagram
participant User as "User"
participant Agent as "create_agent()"
participant LLM as "ChatOpenRouter"
participant Tools as "@tool functions"
User->>Agent : "messages"
Agent->>LLM : "Invoke with tools"
alt Model requests tool call
LLM-->>Agent : "tool_calls"
Agent->>Tools : "Execute function(args)"
Tools-->>Agent : "Result"
Agent->>LLM : "Send tool result"
LLM-->>Agent : "Final answer"
Agent-->>User : "Response"
else No tool call
LLM-->>Agent : "Content"
Agent-->>User : "Response"
end
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:303-398](file://AI_Agent_With _DirectAPI.ipynb#L303-L398)
- [AI_Agent_with_Langchain.ipynb:387-416](file://AI_Agent_with_Langchain.ipynb#L387-L416)

## Detailed Component Analysis

### Native Function Calling Implementation
- Tool definitions:
  - calculate(expression): safe math evaluation with restricted builtins
  - get_current_time(): returns formatted current datetime
  - text_uppercase(text): converts input to uppercase
  - text_word_count(text): counts words in input
- Manual schemas:
  - Each tool is described with name, description, parameters, and required fields
  - Schemas are passed to the OpenRouter chat completions endpoint under tools
- Two-step loop:
  - First request includes tools and tool_choice="auto"
  - If tool_calls present, execute corresponding function(s), append tool results as messages, then second request produces final answer
- Error handling:
  - Detects models without function calling support and provides guidance to switch models
  - Validates function existence before execution

```mermaid
flowchart TD
Start(["Start"]) --> BuildMessages["Build messages + tools schemas"]
BuildMessages --> CallLLM["Call LLM with tools"]
CallLLM --> HasToolCalls{"Has tool_calls?"}
HasToolCalls --> |Yes| ExecuteTools["Execute requested functions"]
ExecuteTools --> AppendResults["Append tool results as messages"]
AppendResults --> CallLLM2["Second LLM call with results"]
CallLLM2 --> FinalAnswer["Return final answer"]
HasToolCalls --> |No| DirectAnswer["Return direct answer"]
FinalAnswer --> End(["End"])
DirectAnswer --> End
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:168-301](file://AI_Agent_With _DirectAPI.ipynb#L168-L301)
- [AI_Agent_With _DirectAPI.ipynb:303-398](file://AI_Agent_With _DirectAPI.ipynb#L303-L398)

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:168-301](file://AI_Agent_With _DirectAPI.ipynb#L168-L301)
- [AI_Agent_With _DirectAPI.ipynb:303-398](file://AI_Agent_With _DirectAPI.ipynb#L303-L398)

### LangChain Agent with Tools (@tool and create_agent)
- Tool definitions:
  - Same four tools as native demo, decorated with @tool
  - Docstrings and type hints inform schema generation
- Agent creation:
  - create_agent(model=llm, tools=[...]) builds an agent that manages the tool-calling loop
- Invocation:
  - agent.invoke({"messages": [...]}) returns messages including tool_calls and final assistant message
  - Inspect tool_calls for transparency; extract final content for user-facing response

```mermaid
classDiagram
class ChatOpenRouter {
+invoke(messages) AIMessage
}
class Agent {
+invoke(input) dict
}
class ToolFunctions {
+calculate(expression) str
+get_current_time() str
+text_uppercase(text) str
+text_word_count(text) str
}
Agent --> ChatOpenRouter : "uses"
Agent --> ToolFunctions : "executes"
```

**Diagram sources**
- [AI_Agent_with_Langchain.ipynb:348-416](file://AI_Agent_with_Langchain.ipynb#L348-L416)

**Section sources**
- [AI_Agent_with_Langchain.ipynb:348-416](file://AI_Agent_with_Langchain.ipynb#L348-L416)

### Adding Weather or Other Utility Tools
- Calculator example:
  - Demonstrates safe evaluation with restricted builtins and error handling
- Time tool:
  - Simple formatting of current datetime
- Text tools:
  - Uppercase conversion and word counting
- Extending to weather APIs:
  - Add a new function with clear docstring and typed parameters
  - Decorate with @tool so LangChain auto-generates schema
  - Include robust error handling for network failures and invalid inputs
  - Register the new tool in the tools list passed to create_agent

Guidance:
- Keep descriptions concise and specific to help the model choose tools correctly
- Validate inputs inside the tool function to avoid downstream errors
- Return human-readable strings or structured data as appropriate

[No sources needed since this section provides general guidance]

### Comparison: Native vs LangChain Abstraction
- Schema management:
  - Native: hand-written JSON schemas per tool
  - LangChain: auto-generated from @tool decorators and function metadata
- Tool loop:
  - Native: manual two-step API calls with explicit tool result injection
  - LangChain: create_agent() orchestrates decide → call → respond
- Error handling:
  - Native: explicit checks for unsupported models and function lookup
  - LangChain: framework-managed retries and structured tool errors; still benefit from defensive coding in tools

**Section sources**
- [README.md:118-130](file://README.md#L118-L130)
- [AI_Agent_With _DirectAPI.ipynb:303-398](file://AI_Agent_With _DirectAPI.ipynb#L303-L398)
- [AI_Agent_with_Langchain.ipynb:387-416](file://AI_Agent_with_Langchain.ipynb#L387-L416)

## Dependency Analysis
- Environment and runtime:
  - python-dotenv for loading API keys
  - requests for direct HTTP calls in native notebook
  - openai client used by RAG modules
  - langchain ecosystem packages for chains, prompts, parsers, tools, and community integrations
  - faiss-cpu and pypdf for vector store and PDF loading in LangChain RAG
  - llama-cpp-python and sentence-transformers for local inference and embeddings

```mermaid
graph TB
subgraph "Native Notebook"
N1["requests"]
N2["dotenv"]
N3["openai"]
end
subgraph "LangChain Notebook"
L1["langchain-core"]
L2["langchain-openrouter"]
L3["langchain-community"]
L4["faiss-cpu"]
L5["pypdf"]
end
subgraph "RAG Modules"
R1["VectorStore_v2.py"]
R2["querykb_v2.py"]
end
N1 --> R1
N2 --> R1
N3 --> R1
L1 --> R1
L2 --> R1
L3 --> R1
L4 --> R1
L5 --> R1
```

**Diagram sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [VectorStore_v2.py:1-433](file://VectorStore_v2.py#L1-L433)
- [querykb_v2.py:1-324](file://querykb_v2.py#L1-L324)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [VectorStore_v2.py:1-433](file://VectorStore_v2.py#L1-L433)
- [querykb_v2.py:1-324](file://querykb_v2.py#L1-L324)

## Performance Considerations
- Token-based chunking:
  - tiktoken ensures consistent chunk sizes across languages and improves retrieval precision
- Batch embedding:
  - Embedding batches reduce API overhead and improve throughput
- Similarity search:
  - Cosine similarity computed with numpy for efficient vector comparisons
- Model parameters:
  - temperature controls creativity; max_tokens limits response length
- Local vs hosted:
  - Local embeddings and GGUF models can reduce latency and dependency on external APIs when available

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
- Function calling errors:
  - Some free models have limited or no function calling support; try switching to a different model
  - Check error messages for specific guidance
- Vector store creation issues:
  - Ensure API keys are valid and documents are readable
  - Verify file formats supported by the chosen notebook
- LangChain import errors:
  - Install dependencies via requirements.txt
  - Uncomment install cell in the notebook if needed
- API key issues:
  - Ensure .env file is present and variable names match exactly
  - Verify keys are valid and not expired

**Section sources**
- [README.md:438-472](file://README.md#L438-L472)

## Conclusion
This project demonstrates two complementary approaches to building AI agents with tools:
- Native function calling with manual schemas and a two-step loop
- LangChain’s @tool decorator and create_agent for automatic schema generation and orchestration

LangChain abstracts away schema management and the tool-calling loop, while preserving full control through well-documented tool functions. The same set of tools (calculator, time, text processing) works in both approaches, making it easy to compare and extend with additional utilities like weather APIs. For production systems, prefer LangChain’s abstractions for maintainability and resilience, while retaining defensive coding within tools for robust error handling.

[No sources needed since this section summarizes without analyzing specific files]