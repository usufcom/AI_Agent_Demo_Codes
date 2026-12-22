# Native API Implementation

<cite>
**Referenced Files in This Document**
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
- [README.md](file://README.md)
- [requirements.txt](file://requirements.txt)
- [env.example](file://env.example)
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
This document explains the native API implementation approach used in the AI Agent Demo project. It focuses on direct HTTP requests to OpenRouter, manual conversation management, and a custom RAG system built without LangChain abstractions. The notebook demonstrates three parts:
- Basic AI agent with direct API calls
- Function calling with manually defined tool schemas
- Custom vector store creation and RAG queries

The goal is to make the underlying mechanics transparent by showing how requests are composed, how conversations are managed, and how embeddings and similarity search are implemented natively.

## Project Structure
The native approach centers around one notebook and two Python modules:
- Notebook: AI_Agent_With _DirectAPI.ipynb
- Vector processing: VectorStore_v2.py
- Query interface: querykb_v2.py
- Supporting files: README.md, requirements.txt, env.example

```mermaid
graph TB
A["Notebook<br/>AI_Agent_With _DirectAPI.ipynb"] --> B["VectorStore_v2.py"]
A --> C["querykb_v2.py"]
B --> D["OpenRouter Embeddings API"]
C --> E["OpenRouter Chat Completions API"]
C --> F["JSON Vector Store<br/>vectorstore/vector_store.json"]
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:543-563](file://AI_Agent_With _DirectAPI.ipynb#L543-L563)
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [querykb_v2.py:31-90](file://querykb_v2.py#L31-L90)

**Section sources**
- [README.md:1-187](file://README.md#L1-L187)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [env.example:1-8](file://env.example#L1-L8)

## Core Components
- Direct OpenRouter chat completions via requests for basic agent behavior
- Manual function calling loop with hand-written tool schemas
- Native vector store builder that loads documents, chunks text, creates embeddings, and saves JSON
- Native RAG query interface that embeds queries, performs cosine similarity search, and composes context-aware prompts

Key responsibilities:
- VectorStore_v2.py: document ingestion, token-based chunking, embedding creation (local or API), JSON persistence
- querykb_v2.py: load JSON store, embed queries, compute cosine similarity, assemble context, call LLM for answers

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:42-105](file://AI_Agent_With _DirectAPI.ipynb#L42-L105)
- [AI_Agent_With _DirectAPI.ipynb:147-429](file://AI_Agent_With _DirectAPI.ipynb#L147-L429)
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [querykb_v2.py:31-90](file://querykb_v2.py#L31-L90)

## Architecture Overview
The native pipeline has three flows:
- Basic chat: user message → OpenRouter chat completions → response
- Function calling: user message → tool schema → model decides → execute tools → final response
- RAG: question → embed → cosine similarity → top-k chunks → prompt assembly → answer

```mermaid
sequenceDiagram
participant U as "User"
participant N as "Notebook"
participant OR as "OpenRouter API"
participant VS as "VectorStore_v2"
participant Q as "querykb_v2.RAG"
Note over U,Q : Basic Chat
U->>N : User message
N->>OR : POST /chat/completions
OR-->>N : Assistant message
N-->>U : Response
Note over U,Q : Function Calling
U->>N : User message
N->>OR : POST /chat/completions with tools
OR-->>N : Tool calls
N->>N : Execute functions
N->>OR : POST /chat/completions with results
OR-->>N : Final response
N-->>U : Answer
Note over U,Q : RAG
U->>Q : Question
Q->>Q : Embed query
Q->>Q : Cosine similarity search
Q->>OR : POST /chat/completions with context
OR-->>Q : Answer
Q-->>U : Answer + context
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:82-104](file://AI_Agent_With _DirectAPI.ipynb#L82-L104)
- [AI_Agent_With _DirectAPI.ipynb:313-398](file://AI_Agent_With _DirectAPI.ipynb#L313-L398)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

## Detailed Component Analysis

### Basic AI Agent: Direct OpenRouter Calls
The notebook sends a structured request to OpenRouter’s chat completions endpoint using requests. It sets headers including Authorization, Content-Type, Referer, and X-OpenRouter-Title, and includes model, messages, temperature, and max_tokens in the payload. Responses are parsed from choices[0].message.content.

Key elements:
- Environment variable loading for API key
- Model selection (e.g., google/gemini-2.5-flash-lite)
- Message array with system and user roles
- Error handling for non-ok responses

```mermaid
flowchart TD
Start(["Start"]) --> LoadEnv["Load .env and API key"]
LoadEnv --> BuildMsg["Build messages array"]
BuildMsg --> PostReq["POST /chat/completions"]
PostReq --> CheckOK{"Response ok?"}
CheckOK --> |Yes| Parse["Parse choices[0].message.content"]
CheckOK --> |No| HandleErr["Print status and error text"]
Parse --> End(["End"])
HandleErr --> End
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:48-104](file://AI_Agent_With _DirectAPI.ipynb#L48-L104)

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:48-104](file://AI_Agent_With _DirectAPI.ipynb#L48-L104)

### Function Calling: Manual Tool Schemas and Two-Step Loop
Function calling is implemented manually:
- Define Python functions
- Map names to functions
- Create OpenRouter-compatible tool schemas
- First API call to decide whether to use tools
- If tool_calls present, execute each function and append tool results
- Second API call to get final response incorporating tool outputs

Important details:
- Tools include calculate, get_current_time, text_uppercase, text_word_count
- Error handling detects unsupported models for function calling
- Conversation history is maintained across calls

```mermaid
sequenceDiagram
participant U as "User"
participant NB as "Notebook"
participant OR as "OpenRouter"
participant FN as "Functions"
U->>NB : User message
NB->>OR : POST with tools and tool_choice=auto
OR-->>NB : assistant_message with tool_calls?
alt Has tool_calls
NB->>FN : Execute function(name, args)
FN-->>NB : result
NB->>OR : POST with tool results appended
OR-->>NB : Final assistant content
else No tool_calls
OR-->>NB : Direct assistant content
end
NB-->>U : Final answer
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:147-429](file://AI_Agent_With _DirectAPI.ipynb#L147-L429)

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:147-429](file://AI_Agent_With _DirectAPI.ipynb#L147-L429)

### Custom Vector Store Creation: VectorStore_v2.py
VectorStore_v2.py implements a native vector store pipeline:
- Initialize with api_provider (openai or openrouter), api_key, embedding_model, chunk_size, chunk_overlap, batch_size
- Load documents from folder supporting PDF, DOCX, TXT, JSON, XLSX, XLS
- Chunk text using tiktoken with configurable overlap
- Embed chunks in batches via local SentenceTransformer or OpenAI-compatible API
- Save vector store as JSON with text, embedding, and metadata

Key methods:
- __init__: client setup for OpenAI or OpenRouter base URL
- load_documents: parse multiple formats and preserve metadata
- chunk_text: token-based splitting with overlap
- embed_chunks: batched embedding creation
- save_vector_store_local: write JSON
- extract_save_vector_store: orchestrate full pipeline

```mermaid
classDiagram
class VectorStore {
-client
-local_embedder
-chunk_size
-chunk_overlap
-batch_size
-embedding_model
+__init__(api_provider, api_key, embedding_model, chunk_size, chunk_overlap, batch_size, local_embedder)
+load_documents(folder_path) Dict[]
+chunk_text(doc) Dict[]
+embed_chunks(chunks) Dict[]
+save_vector_store_local(embeddings, path) void
+extract_save_vector_store(kb_folder, vector_store_path) void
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

### RAG Queries: querykb_v2.py
querykb_v2.py provides a native RAG query interface:
- Initialize with vector_store_path, api_provider, api_key, embedding_model, chat_model, optional local models
- Load JSON vector store
- Embed query via local embedder or OpenRouter/OpenAI
- Compute cosine similarity against all stored embeddings
- Return top-k similar chunks with metadata
- Compose context and call LLM for answer

Key methods:
- __init__: provider setup and optional vector store loading
- load_vector_store_local: read JSON
- _create_embedding: local or API embedding
- cosine_similarity: numpy-based dot product normalization
- search: embed query, compare, sort, return top_k
- askAI: retrieve context, build prompt, generate answer

```mermaid
flowchart TD
Start(["askAI(query, system_prompt, k)"]) --> CheckStore{"Vector store loaded?"}
CheckStore --> |No| RaiseErr["Raise ValueError"]
CheckStore --> |Yes| Search["search(query, top_k=k)"]
Search --> EmbedQ["_create_embedding(query)"]
EmbedQ --> Compare["cosine_similarity(query_emb, item.embedding)"]
Compare --> Sort["Sort similarities descending"]
Sort --> TopK["Return top_k items"]
TopK --> Assemble["Assemble context with metadata"]
Assemble --> Prompt["Build messages with system + context"]
Prompt --> CallLLM{"Local LLM or API?"}
CallLLM --> |Local| LocalGen["local_llm.create_chat_completion(...)"]
CallLLM --> |OpenRouter| ORGen["requests.post /chat/completions"]
CallLLM --> |OpenAI| OAGen["client.chat.completions.create(...)"]
LocalGen --> Return(["Return answer, context"])
ORGen --> Return
OAGen --> Return
```

**Diagram sources**
- [querykb_v2.py:31-90](file://querykb_v2.py#L31-L90)
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

**Section sources**
- [querykb_v2.py:31-90](file://querykb_v2.py#L31-L90)
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

### Notebook Integration Points
The notebook wires together the components:
- Part 1: Basic chat via requests
- Part 2: Function calling with manual schemas and two-step loop
- Part 3: RAG using VectorStore_v2 and querykb_v2

Example integration paths:
- Creating vector store: instantiate VectorStore with api_provider, api_key, embedding_model, chunk settings; call extract_save_vector_store
- Querying knowledge base: instantiate RAG with vector_store_path, api_provider, api_key, embedding_model, chat_model; call askAI with system prompt and user message

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:543-563](file://AI_Agent_With _DirectAPI.ipynb#L543-L563)
- [AI_Agent_With _DirectAPI.ipynb:637-668](file://AI_Agent_With _DirectAPI.ipynb#L637-L668)

## Dependency Analysis
Native dependencies include:
- python-dotenv for environment variables
- requests for HTTP calls
- openai client for embeddings/chat when not using raw requests
- numpy for vector math
- tiktoken for token-based chunking
- PyPDF2, python-docx, openpyxl, xlrd for document parsing
- Optional sentence-transformers for local embeddings
- llama-cpp-python for local LLM inference
- faiss-cpu for LangChain notebook (not used by native modules)

```mermaid
graph TB
subgraph "Native Modules"
V["VectorStore_v2.py"]
Q["querykb_v2.py"]
end
subgraph "Notebook"
N["AI_Agent_With _DirectAPI.ipynb"]
end
subgraph "External APIs"
OR["OpenRouter API"]
OA["OpenAI API"]
end
subgraph "Libraries"
RE["requests"]
NP["numpy"]
TK["tiktoken"]
PY["PyPDF2/docx/openpyxl/xlrd"]
ST["sentence-transformers (optional)"]
LC["llama-cpp-python (optional)"]
end
N --> V
N --> Q
V --> OR
V --> OA
Q --> OR
Q --> OA
V --> RE
V --> NP
V --> TK
V --> PY
Q --> RE
Q --> NP
Q --> TK
V --> ST
Q --> LC
```

**Diagram sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [VectorStore_v2.py:23-33](file://VectorStore_v2.py#L23-L33)
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Performance Considerations
- Token-based chunking with tiktoken ensures consistent chunk sizes across languages and reduces fragmentation compared to character splitting
- Batch embedding reduces API overhead and improves throughput; batch_size defaults to 16
- Cosine similarity uses numpy for efficient vector operations
- Overlap between chunks preserves context at boundaries, improving retrieval quality
- Temperature and max_tokens control response creativity and length; lower temperature yields more focused answers
- For large corpora, consider increasing top_k cautiously to balance context breadth and noise
- Local embeddings and local LLMs remove network latency but require hardware resources

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Function calling errors: Some free models may not support function calling; switch to a different model and check error messages
- API key issues: Ensure .env contains correct keys and matches expected variable names
- Vector store creation failures: Validate API keys, ensure docs are readable, and confirm supported file formats
- Import errors: Install dependencies from requirements.txt

Patterns in code:
- Non-ok responses print status and error text
- Missing API keys raise ValueError with provider name
- Unsupported providers raise ValueError during initialization

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:99-104](file://AI_Agent_With _DirectAPI.ipynb#L99-L104)
- [AI_Agent_With _DirectAPI.ipynb:329-338](file://AI_Agent_With _DirectAPI.ipynb#L329-L338)
- [VectorStore_v2.py:76-87](file://VectorStore_v2.py#L76-L87)
- [querykb_v2.py:74-83](file://querykb_v2.py#L74-L83)
- [README.md:438-472](file://README.md#L438-L472)

## Conclusion
The native API implementation provides a clear, low-level view of agentic AI and RAG:
- Direct HTTP requests expose the exact shape of API payloads and responses
- Manual function calling clarifies the two-step loop and schema requirements
- Custom vector store and RAG query logic show token-based chunking, embedding creation, cosine similarity, and context assembly

Compared to framework-based solutions:
- Advantages: transparency, minimal dependencies, fine-grained control, easier debugging
- Trade-offs: more boilerplate, manual error handling, no built-in orchestration, need to manage batching and retries yourself

For production systems, frameworks can reduce complexity and provide robust abstractions, but understanding the native approach helps diagnose issues and optimize performance.

[No sources needed since this section summarizes without analyzing specific files]