# Basic AI Agent with Direct API Calls

<cite>
**Referenced Files in This Document**
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
- [README.md](file://README.md)
- [env.example](file://env.example)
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
This document explains how to implement a basic AI agent using direct HTTP requests to the OpenRouter API, covering model selection, message formatting, and response handling. It also documents key parameters such as temperature and max_tokens, shows how to structure system and user messages, make POST requests to the OpenRouter endpoint, parse JSON responses, and handle errors. Finally, it compares this direct-API approach with framework-based solutions like LangChain.

## Project Structure
The repository provides three notebooks demonstrating different approaches:
- Native direct API calls (OpenRouter) with custom RAG modules
- LangChain-based implementation
- Local LLM inference with local embeddings

For this guide, we focus on the native direct API notebook and its supporting Python modules for vector store creation and querying.

```mermaid
graph TB
A["Notebook<br/>AI_Agent_With _DirectAPI.ipynb"] --> B["Vector Store Creation<br/>VectorStore_v2.py"]
A --> C["RAG Query Interface<br/>querykb_v2.py"]
D["Environment Config<br/>env.example"] --> A
E["Dependencies<br/>requirements.txt"] --> A
F["Project README<br/>README.md"] --> A
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:1-739](file://AI_Agent_With _DirectAPI.ipynb#L1-L739)
- [VectorStore_v2.py:1-433](file://VectorStore_v2.py#L1-L433)
- [querykb_v2.py:1-324](file://querykb_v2.py#L1-L324)
- [env.example:1-8](file://env.example#L1-L8)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [README.md:1-519](file://README.md#L1-L519)

**Section sources**
- [README.md:1-519](file://README.md#L1-L519)

## Core Components
- Direct OpenRouter chat completions via HTTP POST
- Function calling loop with tool schemas and execution
- Vector store creation from multiple file formats
- Cosine similarity search and context-aware Q&A

Key responsibilities:
- Notebook orchestrates API calls, message construction, and parsing
- VectorStore_v2.py handles document loading, chunking, embedding, and JSON storage
- querykb_v2.py loads the vector store, performs similarity search, and generates answers

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:42-106](file://AI_Agent_With _DirectAPI.ipynb#L42-L106)
- [AI_Agent_With _DirectAPI.ipynb:141-429](file://AI_Agent_With _DirectAPI.ipynb#L141-L429)
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)

## Architecture Overview
The direct-API architecture is minimal and explicit:
- Client code sends HTTP POST requests to OpenRouter endpoints
- Messages are structured as role/content pairs
- Responses are parsed from JSON payloads
- Optional function calling adds a two-step loop where the model decides when to call tools

```mermaid
sequenceDiagram
participant User as "User"
participant App as "Agent Code"
participant OR as "OpenRouter API"
participant Tools as "Local Functions"
User->>App : "Send user message"
App->>OR : "POST /chat/completions<br/>model, messages, params"
OR-->>App : "JSON response with choices[0].message"
App->>App : "Parse content or tool_calls"
alt Model wants to call tools
App->>Tools : "Execute selected function(s)"
Tools-->>App : "Return results"
App->>OR : "POST /chat/completions<br/>with tool results"
OR-->>App : "Final assistant message"
else No tool calls
App-->>User : "Display assistant content"
end
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:82-104](file://AI_Agent_With _DirectAPI.ipynb#L82-L104)
- [AI_Agent_With _DirectAPI.ipynb:305-399](file://AI_Agent_With _DirectAPI.ipynb#L305-L399)

## Detailed Component Analysis

### Basic Chat Completions Workflow
- Construct messages with system and user roles
- Send POST request to https://openrouter.ai/api/v1/chat/completions
- Include Authorization header with Bearer token
- Provide model, messages, temperature, and max_tokens
- Parse JSON response to extract assistant content

```mermaid
flowchart TD
Start(["Start"]) --> BuildMsgs["Build messages<br/>(system + user)"]
BuildMsgs --> PostReq["POST /chat/completions<br/>headers + json payload"]
PostReq --> CheckOK{"HTTP OK?"}
CheckOK --> |No| HandleErr["Handle error status/text"]
CheckOK --> |Yes| ParseResp["Parse JSON<br/>choices[0].message.content"]
ParseResp --> Display["Display response"]
HandleErr --> End(["End"])
Display --> End
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:76-104](file://AI_Agent_With _DirectAPI.ipynb#L76-L104)

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:76-104](file://AI_Agent_With _DirectAPI.ipynb#L76-L104)

### Function Calling (Tool Use) Workflow
- Define tools as OpenRouter-compatible JSON schemas
- Send initial request with tools and tool_choice="auto"
- If model returns tool_calls, execute corresponding functions
- Append tool results as messages and send a second request to get final answer

```mermaid
sequenceDiagram
participant App as "Agent Code"
participant OR as "OpenRouter API"
participant Func as "Local Functions"
App->>OR : "POST /chat/completions<br/>messages + tools + tool_choice=auto"
OR-->>App : "assistant message with tool_calls?"
alt Has tool_calls
App->>Func : "Execute function(name, args)"
Func-->>App : "Result"
App->>OR : "POST /chat/completions<br/>messages + tools + tool results"
OR-->>App : "Final assistant content"
else No tool_calls
OR-->>App : "Assistant content"
end
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:237-301](file://AI_Agent_With _DirectAPI.ipynb#L237-L301)
- [AI_Agent_With _DirectAPI.ipynb:305-399](file://AI_Agent_With _DirectAPI.ipynb#L305-L399)

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:237-301](file://AI_Agent_With _DirectAPI.ipynb#L237-L301)
- [AI_Agent_With _DirectAPI.ipynb:305-399](file://AI_Agent_With _DirectAPI.ipynb#L305-L399)

### Vector Store Creation (Native Implementation)
- Load documents from supported formats (PDF, DOCX, XLSX/XLS, TXT, JSON)
- Chunk text using tiktoken with configurable size and overlap
- Create embeddings via OpenAI-compatible client (OpenRouter base URL)
- Save vector store as JSON with metadata

```mermaid
classDiagram
class VectorStore {
+__init__(api_provider, api_key, embedding_model, chunk_size, chunk_overlap, batch_size, local_embedder)
+load_documents(folder_path) Dict[]
+chunk_text(doc) Dict[]
+embed_chunks(chunks) Dict[]
+save_vector_store_local(embeddings, path) void
+extract_save_vector_store(kb_folder, path) void
}
```

**Diagram sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)

**Section sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)

### RAG Query Interface (Cosine Similarity + Answer Generation)
- Load vector store JSON
- Embed query (local embedder or OpenRouter embeddings endpoint)
- Compute cosine similarity across stored embeddings
- Retrieve top-k chunks and assemble context
- Generate answer via local LLM, OpenRouter, or OpenAI client

```mermaid
flowchart TD
S(["Start askAI"]) --> LoadVS["Load vector store"]
LoadVS --> EmbedQ["Embed query"]
EmbedQ --> Sim["Compute cosine similarity"]
Sim --> SortTopK["Sort by score, take top-k"]
SortTopK --> Context["Assemble context from chunks"]
Context --> Gen["Generate answer<br/>(local/OpenRouter/OpenAI)"]
Gen --> Return(["Return answer + context"])
```

**Diagram sources**
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

**Section sources**
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

## Dependency Analysis
- The notebook uses requests, python-dotenv, and standard libraries to interact with OpenRouter
- VectorStore_v2.py depends on openai client (configured with OpenRouter base URL), tiktoken, PyPDF2, python-docx, openpyxl, xlrd
- querykb_v2.py uses numpy for cosine similarity and requests for OpenRouter embeddings and chat completions

```mermaid
graph LR
NB["Notebook<br/>AI_Agent_With _DirectAPI.ipynb"] --> REQ["requests"]
NB --> DOTENV["python-dotenv"]
VS["VectorStore_v2.py"] --> OA["openai (base_url=openrouter)"]
VS --> TK["tiktoken"]
VS --> PDF["PyPDF2"]
VS --> DOCX["python-docx"]
VS --> XLSX["openpyxl"]
VS --> XLS["xlrd"]
QA["querykb_v2.py"] --> NP["numpy"]
QA --> REQ2["requests"]
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:48-52](file://AI_Agent_With _DirectAPI.ipynb#L48-L52)
- [VectorStore_v2.py:23-34](file://VectorStore_v2.py#L23-L34)
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Performance Considerations
- Batch embedding reduces API overhead; tune batch_size based on memory and throughput needs
- Token-based chunking with overlap balances context preservation and retrieval precision
- Temperature controls creativity vs determinism; lower values yield more focused outputs
- max_tokens caps response length; set appropriately for expected answer size
- Cosine similarity is O(n*d) per query; consider indexing strategies for large stores

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Function calling errors: Some free models have limited support; switch models or check error messages
- API key issues: Ensure .env contains correct variable names and valid keys
- Vector store creation failures: Verify readable docs and supported formats; confirm API keys
- Import errors: Install dependencies from requirements.txt

**Section sources**
- [README.md:438-473](file://README.md#L438-L473)
- [AI_Agent_With _DirectAPI.ipynb:329-338](file://AI_Agent_With _DirectAPI.ipynb#L329-L338)

## Conclusion
Using direct HTTP requests to OpenRouter provides a transparent, minimal dependency approach to building an AI agent. You control message formatting, parameter tuning, and error handling explicitly. While frameworks like LangChain simplify orchestration, the direct-API pattern offers clarity and flexibility, making it ideal for learning fundamentals and tailoring behavior precisely.

[No sources needed since this section summarizes without analyzing specific files]