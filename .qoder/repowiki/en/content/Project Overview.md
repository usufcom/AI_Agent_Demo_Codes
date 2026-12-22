# Project Overview

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
- [AI_Agent_with_Langchain.ipynb](file://AI_Agent_with_Langchain.ipynb)
- [AI_Agent_With_LocalLLM.ipynb](file://AI_Agent_With_LocalLLM.ipynb)
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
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
This educational project demonstrates Agentic AI and Retrieval-Augmented Generation (RAG) through three distinct implementation approaches:
- Native API calls to OpenRouter for chat completions, function calling, and custom RAG using JSON vector stores
- LangChain framework abstractions with LCEL chains, agents, tools, and FAISS-based retrieval
- Local inference with GGUF models and local embeddings for fully offline RAG

The notebooks are designed as a progressive learning path from foundational HTTP/API usage to higher-level frameworks and finally to self-hosted, privacy-preserving inference. The target audience is beginners to intermediate developers who want to understand both the theory and hands-on practice of building AI agents and RAG systems.

Key learning outcomes include:
- Understanding how LLM APIs work under the hood
- Implementing tool/function calling loops manually and via frameworks
- Building document knowledge bases, chunking strategies, and embedding pipelines
- Comparing native vs framework implementations
- Running local LLMs and embeddings without external API dependencies

**Section sources**
- [README.md:1-15](file://README.md#L1-L15)
- [README.md:115-131](file://README.md#L115-L131)

## Project Structure
The repository centers around three Jupyter notebooks that share common Python modules for vector store creation and querying. Supporting assets include dependency definitions, environment examples, and diagrams used by the notebooks.

```mermaid
graph TB
A["AI_Agent_With _DirectAPI.ipynb"] --> B["VectorStore_v2.py"]
A --> C["querykb_v2.py"]
D["AI_Agent_with_Langchain.ipynb"] --> E["LangChain ecosystem<br/>FAISS index"]
F["AI_Agent_With_LocalLLM.ipynb"] --> B
F --> C
G["vectorstore/"] --> H["vector_store.json"]
G --> I["langchain_faiss/"]
G --> J["local_vector_store.json"]
K["docs/"] --> B
K --> C
L["requirements.txt"] --> A
L --> D
L --> F
```

**Diagram sources**
- [README.md:169-187](file://README.md#L169-L187)
- [VectorStore_v2.py:397-433](file://VectorStore_v2.py#L397-L433)
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)

**Section sources**
- [README.md:169-187](file://README.md#L169-L187)

## Core Components
- Native API notebook: Demonstrates direct HTTP requests to OpenRouter, manual function-calling loop, and custom RAG using VectorStore_v2.py and querykb_v2.py.
- LangChain notebook: Mirrors the same three-part structure using ChatOpenRouter, LCEL chains, create_agent(), and FAISS-based retrieval.
- Local LLM notebook: Uses llama-cpp-python for GGUF inference and sentence-transformers for local embeddings; builds and queries a local vector store.

Shared modules:
- VectorStore_v2.py: Loads multiple document formats, token-based chunking, batch embedding creation (API or local), and JSON persistence.
- querykb_v2.py: Loads JSON vector stores, performs cosine similarity search, and generates context-aware answers via local LLM or API providers.

These components collectively bridge theoretical concepts (function calling, retrieval, embeddings) with practical code paths across three implementation styles.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:1-20](file://AI_Agent_With _DirectAPI.ipynb#L1-L20)
- [AI_Agent_with_Langchain.ipynb:79-111](file://AI_Agent_with_Langchain.ipynb#L79-L111)
- [AI_Agent_With_LocalLLM.ipynb:1-24](file://AI_Agent_With_LocalLLM.ipynb#L1-L24)
- [VectorStore_v2.py:1-21](file://VectorStore_v2.py#L1-L21)
- [querykb_v2.py:1-20](file://querykb_v2.py#L1-L20)

## Architecture Overview
The system supports three parallel workflows that converge on similar goals: basic chat, tool use, and RAG.

```mermaid
graph TB
subgraph "Native API Approach"
N1["HTTP requests to OpenRouter"]
N2["Manual function-calling loop"]
N3["VectorStore_v2.py + querykb_v2.py"]
N1 --> N2
N2 --> N3
end
subgraph "LangChain Approach"
L1["ChatOpenRouter + LCEL"]
L2["create_agent() + @tool"]
L3["FAISS retriever + RAG chain"]
L1 --> L2
L2 --> L3
end
subgraph "Local LLM Approach"
O1["llama-cpp-python GGUF"]
O2["sentence-transformers"]
O3["Local vector store JSON"]
O1 --> O3
O2 --> O3
end
N3 --> P["Context-aware answers"]
L3 --> P
O3 --> P
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:42-105](file://AI_Agent_With _DirectAPI.ipynb#L42-L105)
- [AI_Agent_With _DirectAPI.ipynb:141-429](file://AI_Agent_With _DirectAPI.ipynb#L141-L429)
- [AI_Agent_with_Langchain.ipynb:79-111](file://AI_Agent_with_Langchain.ipynb#L79-L111)
- [AI_Agent_With_LocalLLM.ipynb:53-117](file://AI_Agent_With_LocalLLM.ipynb#L53-L117)
- [VectorStore_v2.py:397-433](file://VectorStore_v2.py#L397-L433)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

## Detailed Component Analysis

### Native API Notebook: Direct Requests, Function Calling, Custom RAG
This notebook shows:
- Basic chat via requests.post to OpenRouter’s chat completions endpoint
- Manual function-calling loop where the model decides when to call tools, executes Python functions, and returns results back to the model
- RAG pipeline using VectorStore_v2.py for indexing and querykb_v2.py for similarity search and answer generation

```mermaid
sequenceDiagram
participant U as "User"
participant NB as "Native Notebook"
participant OR as "OpenRouter API"
participant VS as "VectorStore_v2.py"
participant QK as "querykb_v2.py"
U->>NB : "Send user message"
NB->>OR : "POST /chat/completions"
OR-->>NB : "Assistant response"
NB->>NB : "Check tool_calls"
alt "Tool call requested"
NB->>NB : "Execute Python function"
NB->>OR : "POST /chat/completions with tool results"
OR-->>NB : "Final response"
else "No tool call"
NB-->>U : "Direct response"
end
U->>NB : "Ask question against docs"
NB->>VS : "extract_save_vector_store(docs, json)"
NB->>QK : "askAI(query, system_prompt)"
QK->>QK : "cosine_similarity search"
QK->>OR : "POST /chat/completions with context"
OR-->>QK : "Answer"
QK-->>NB : "Answer + used_context"
NB-->>U : "Response"
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:42-105](file://AI_Agent_With _DirectAPI.ipynb#L42-L105)
- [AI_Agent_With _DirectAPI.ipynb:141-429](file://AI_Agent_With _DirectAPI.ipynb#L141-L429)
- [VectorStore_v2.py:397-433](file://VectorStore_v2.py#L397-L433)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:42-105](file://AI_Agent_With _DirectAPI.ipynb#L42-L105)
- [AI_Agent_With _DirectAPI.ipynb:141-429](file://AI_Agent_With _DirectAPI.ipynb#L141-L429)
- [AI_Agent_With _DirectAPI.ipynb:529-563](file://AI_Agent_With _DirectAPI.ipynb#L529-L563)
- [AI_Agent_With _DirectAPI.ipynb:637-668](file://AI_Agent_With _DirectAPI.ipynb#L637-L668)

### LangChain Notebook: Framework Abstractions and LCEL Chains
This notebook mirrors the native approach using LangChain:
- ChatOpenRouter for model access
- LCEL chains for prompt templating and output parsing
- create_agent() with @tool-decorated functions for automatic tool selection
- PDF loading, text splitting, OpenAI-compatible embeddings, and FAISS storage for RAG

```mermaid
flowchart TD
A["Prompt Template"] --> B["ChatOpenRouter"]
B --> C["StrOutputParser"]
D["User Query"] --> E["create_agent()"]
E --> F["@tool functions"]
F --> G["Final Answer"]
H["PDF Docs"] --> I["RecursiveCharacterTextSplitter"]
I --> J["Embeddings"]
J --> K["FAISS Index"]
K --> L["Retriever"]
L --> M["RAG Chain"]
M --> G
```

**Diagram sources**
- [AI_Agent_with_Langchain.ipynb:79-111](file://AI_Agent_with_Langchain.ipynb#L79-L111)

**Section sources**
- [AI_Agent_with_Langchain.ipynb:79-111](file://AI_Agent_with_Langchain.ipynb#L79-L111)

### Local LLM Notebook: Offline Inference and Embeddings
This notebook runs entirely on local hardware:
- GGUF language model via llama-cpp-python
- Local embeddings via sentence-transformers
- Builds a local vector store from docs/ and queries it with progress callbacks and timing

```mermaid
flowchart TD
Start(["Start"]) --> LoadLLM["Load GGUF model"]
LoadLLM --> TestPrompt["Run sample prompt"]
TestPrompt --> LoadEmbed["Load local SentenceTransformer"]
LoadEmbed --> BuildIndex["Build vector index from docs/"]
BuildIndex --> SaveIndex["Save local_vector_store.json"]
SaveIndex --> Query["Embed question locally"]
Query --> Search["Cosine similarity search"]
Search --> Context["Assemble context"]
Context --> Generate["Generate answer with local LLM"]
Generate --> End(["End"])
```

**Diagram sources**
- [AI_Agent_With_LocalLLM.ipynb:53-117](file://AI_Agent_With_LocalLLM.ipynb#L53-L117)
- [AI_Agent_With_LocalLLM.ipynb:123-193](file://AI_Agent_With_LocalLLM.ipynb#L123-L193)
- [AI_Agent_With_LocalLLM.ipynb:200-238](file://AI_Agent_With_LocalLLM.ipynb#L200-L238)
- [AI_Agent_With_LocalLLM.ipynb:245-320](file://AI_Agent_With_LocalLLM.ipynb#L245-L320)

**Section sources**
- [AI_Agent_With_LocalLLM.ipynb:53-117](file://AI_Agent_With_LocalLLM.ipynb#L53-L117)
- [AI_Agent_With_LocalLLM.ipynb:123-193](file://AI_Agent_With_LocalLLM.ipynb#L123-L193)
- [AI_Agent_With_LocalLLM.ipynb:200-238](file://AI_Agent_With_LocalLLM.ipynb#L200-L238)
- [AI_Agent_With_LocalLLM.ipynb:245-320](file://AI_Agent_With_LocalLLM.ipynb#L245-L320)

### Shared Modules: Vector Store and RAG Query Interface
VectorStore_v2.py provides:
- Multi-format document loading (PDF, DOCX, XLSX/XLS, TXT, JSON)
- Token-based chunking with tiktoken
- Batch embedding creation via OpenAI client or local embedder
- JSON persistence for vector stores

querykb_v2.py provides:
- Loading JSON vector stores
- Cosine similarity search
- askAI method supporting local LLM or API providers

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
class RAG {
+__init__(vector_store_path, api_provider, api_key, embedding_model, chat_model, local_embedder, local_llm)
+load_vector_store_local(path) list
+_create_embedding(text) list
+cosine_similarity(a, b) float
+search(query, top_k, progress_callback) list
+askAI(query, system_prompt, k, progress_callback) tuple
}
VectorStore <.. RAG : "produces JSON vector store"
```

**Diagram sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-369](file://VectorStore_v2.py#L260-L369)
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-174](file://querykb_v2.py#L114-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

**Section sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-369](file://VectorStore_v2.py#L260-L369)
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-174](file://querykb_v2.py#L114-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

## Dependency Analysis
The project uses a layered dependency set:
- Environment and networking: python-dotenv, requests
- OpenAI-compatible clients: openai
- Numerical operations: numpy
- Text processing: tiktoken, PyPDF2, python-docx, openpyxl, xlrd
- LangChain ecosystem: langchain, langchain-core, langchain-openrouter, langchain-community, langchain-text-splitters, langchain-openai
- Local inference: llama-cpp-python, sentence-transformers
- Vector storage: faiss-cpu, pypdf

```mermaid
graph LR
A["requests"] --> B["OpenRouter API"]
C["openai"] --> B
D["tiktoken"] --> E["Chunking"]
F["PyPDF2/python-docx/openpyxl/xlrd"] --> E
G["numpy"] --> H["Similarity Search"]
I["langchain-*"] --> J["Chains/Agents/RAG"]
K["llama-cpp-python"] --> L["Local GGUF"]
M["sentence-transformers"] --> N["Local Embeddings"]
O["faiss-cpu"] --> P["FAISS Index"]
```

**Diagram sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Performance Considerations
- Chunk size and overlap affect retrieval precision and context window usage. Smaller chunks improve precision but may lose context; larger chunks risk truncation.
- Batch embedding reduces API overhead and improves throughput.
- Cosine similarity search scales linearly with the number of stored chunks; consider filtering or pre-indexing for large corpora.
- Local inference performance depends on GPU offloading and CPU threads; measure generation time and adjust n_gpu_layers and n_threads accordingly.
- Temperature and max_tokens influence creativity and response length; tune based on task requirements.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Function calling errors: Some free models have limited support; switch models or verify tool_choice configuration.
- Vector store creation failures: Ensure API keys are valid and documents are readable; verify supported file formats per notebook.
- LangChain import errors: Install all dependencies from requirements.txt; uncomment the install cell if present.
- API key issues: Confirm .env file location and variable names match OPENROUTER_API_KEY and OPENAI_API_KEY.

**Section sources**
- [README.md:438-472](file://README.md#L438-L472)

## Conclusion
This project offers a structured pathway from low-level API interactions to high-level framework abstractions and finally to fully local inference. By comparing native, LangChain, and local approaches, learners gain practical insight into:
- How LLM APIs and function calling work
- How to build and query vector stores for domain-specific knowledge
- When to choose frameworks versus minimal dependencies
- How to run AI agents and RAG systems offline

The shared modules ensure consistent behavior across approaches while highlighting trade-offs in complexity, control, and portability.

[No sources needed since this section summarizes without analyzing specific files]