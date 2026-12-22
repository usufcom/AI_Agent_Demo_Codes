# RAG Query Interface

<cite>
**Referenced Files in This Document**
- [querykb_v2.py](file://querykb_v2.py)
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [README.md](file://README.md)
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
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
10. [Appendices](#appendices)

## Introduction
This document explains the RAG query interface implementation used by the project’s native vector store pipeline. It focuses on cosine similarity search, context assembly, and response generation workflows. The documentation covers the RAG class interface (initialization parameters, askAI method signature, return values), the end-to-end query processing pipeline from question embedding to top-k chunk retrieval and context-aware answer generation, progress callbacks, error handling patterns, performance metrics collection, integration with OpenRouter and OpenAI embedding providers, customization options for similarity thresholds, chunk limits, and prompt templates, plus troubleshooting guidance and optimization techniques.

## Project Structure
The RAG system is implemented across two core modules:
- VectorStore_v2.py: Builds and persists a JSON-based vector store from multiple document formats, performs token-based chunking, and creates embeddings either locally or via API.
- querykb_v2.py: Loads the persisted vector store, performs cosine similarity search, assembles context, and generates answers using local models or OpenAI-compatible APIs (OpenRouter or OpenAI).

```mermaid
graph TB
A["User Question"] --> B["RAG.search(query, top_k)"]
B --> C["_create_embedding(query)"]
C --> D{"Local Embedder?"}
D --> |Yes| E["Local SentenceTransformer encode()"]
D --> |No| F{"Provider?"}
F --> |OpenRouter| G["POST /embeddings (OpenRouter)"]
F --> |OpenAI| H["client.embeddings.create()"]
B --> I["cosine_similarity(query_emb, doc_emb)"]
I --> J["Sort by score, return top-k"]
J --> K["RAG.askAI(query, system_prompt, k)"]
K --> L["Assemble context from retrieved chunks"]
L --> M{"Local LLM?"}
M --> |Yes| N["local_llm.create_chat_completion()"]
M --> |No| O{"Provider?"}
O --> |OpenRouter| P["POST /chat/completions (OpenRouter)"]
O --> |OpenAI| Q["client.chat.completions.create()"]
P --> R["Return (answer, context)"]
Q --> R
N --> R
```

**Diagram sources**
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

**Section sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [README.md:169-187](file://README.md#L169-L187)

## Core Components
- RAG class: Provides initialization for API providers, optional local embedder/LLM, loading of JSON vector store, cosine similarity search, and askAI for context-aware responses.
- VectorStore class: Handles document ingestion, token-based chunking, batched embedding creation, and JSON persistence.

Key responsibilities:
- RAG._create_embedding: Encodes queries using local embedder or provider-specific endpoints.
- RAG.cosine_similarity: Computes dot product normalized by vector norms.
- RAG.search: Embeds query, computes similarity scores against all stored embeddings, sorts, and returns top-k results.
- RAG.askAI: Retrieves top-k chunks, assembles context with metadata, builds messages, and calls local or remote LLM to generate an answer.

**Section sources**
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)

## Architecture Overview
The RAG architecture integrates three main stages:
1. Indexing (offline): Documents are loaded, chunked, embedded, and saved to a JSON vector store.
2. Retrieval (online): Queries are embedded and compared against stored embeddings using cosine similarity; top-k chunks are returned.
3. Generation (online): Retrieved chunks are assembled into context and sent to a chat model (local or via OpenRouter/OpenAI) to produce a grounded answer.

```mermaid
sequenceDiagram
participant User as "Caller"
participant RAG as "RAG"
participant Store as "JSON Vector Store"
participant Embed as "Embedding Provider"
participant LLM as "Chat Model Provider"
User->>RAG : askAI(query, system_prompt, k)
RAG->>Store : load_vector_store_local(path)
RAG->>RAG : search(query, top_k=k)
RAG->>Embed : _create_embedding(query)
Embed-->>RAG : query_emb
RAG->>Store : iterate items
RAG->>RAG : cosine_similarity(query_emb, item.embedding)
RAG-->>RAG : similarities[ : k]
RAG->>RAG : assemble context from chunks + metadata
RAG->>LLM : create_chat_completion(messages)
LLM-->>RAG : ai_text
RAG-->>User : (ai_text, context)
```

**Diagram sources**
- [querykb_v2.py:89-112](file://querykb_v2.py#L89-L112)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

## Detailed Component Analysis

### RAG Class Interface
Initialization parameters:
- vector_store_path: Path to JSON file containing embeddings, text, and metadata.
- api_provider: 'openai' or 'openrouter'.
- api_key: Optional; if None, loaded from environment variables based on provider.
- embedding_model: Model name for query embeddings.
- chat_model: Model name for generating answers.
- local_embedder: Optional local SentenceTransformer-compatible embedder.
- local_llm: Optional local llama-cpp-compatible chat model.

askAI method signature:
- Parameters: query (str), system_prompt (str), k (int, default 5), progress_callback (Optional[Callable[[str], None]]).
- Returns: tuple (ai_text: str, context: str).

search method signature:
- Parameters: query (str), top_k (int, default 3), progress_callback (Optional[Callable[[str], None]]).
- Returns: list of tuples (similarity_score, text, metadata) sorted by similarity descending.

Progress callbacks:
- Invoked at key steps: embedding query, comparing embeddings, assembling context, and generating answers.

Error handling:
- Raises ValueError if vector store is not loaded.
- Uses requests.raise_for_status() for HTTP errors when calling OpenRouter.
- Validates api_provider and raises ValueError for unsupported providers.

Customization options:
- Similarity threshold: Not built-in; use similarity scores from search to filter results before passing to askAI.
- Chunk limits: Controlled during indexing via VectorStore.chunk_size and chunk_overlap; adjust k in askAI to control number of retrieved chunks.
- Prompt templates: Pass custom system_prompt to askAI to shape behavior and grounding instructions.

Integration patterns:
- OpenRouter embeddings: POST to https://openrouter.ai/api/v1/embeddings with Authorization header and required headers.
- OpenAI embeddings: client.embeddings.create(model, input=[text]).
- Local embeddings: local_embedder.encode(text, normalize_embeddings=True) with optional prefix for multilingual-e5 models.
- Chat completions: local_llm.create_chat_completion(messages, temperature, max_tokens); OpenRouter POST /chat/completions; OpenAI client.chat.completions.create(model, messages).

```mermaid
classDiagram
class RAG {
+string api_provider
+string api_key
+OpenAI client
+local_embedder
+local_llm
+list vector_store
+__init__(vector_store_path, api_provider, api_key, embedding_model, chat_model, local_embedder, local_llm)
+load_vector_store_local(vector_store_path) list
-_create_embedding(text) list
+cosine_similarity(a, b) float
+search(query, top_k, progress_callback) list
+askAI(query, system_prompt, k, progress_callback) tuple
}
```

**Diagram sources**
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

**Section sources**
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

### Cosine Similarity Search Algorithm
- Computation: dot product divided by the product of Euclidean norms of both vectors.
- Inputs: query embedding and each document embedding.
- Output: scalar similarity score between -1 and 1; higher indicates more similar content.
- Sorting: Results are sorted by score descending and sliced to top-k.

Complexity:
- Time: O(N * D) where N is number of stored embeddings and D is embedding dimension.
- Space: O(N) to store similarity scores before sorting.

Optimization opportunities:
- Use numpy vectorized operations for batch similarity computation.
- Pre-normalize embeddings to reduce per-query norm computations.
- Filter by similarity threshold before returning results.

**Section sources**
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)

### Context Assembly Mechanisms
- Retrieved chunks are iterated and combined into a single context string.
- Each chunk includes source details extracted from metadata: source filename, page, sheet, table_index, sheet_index.
- Context format: "[Source: ...]\n{text}" joined by double newlines.

Transparency:
- The returned context can be logged or displayed to show which chunks contributed to the answer.

**Section sources**
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

### Response Generation Workflows
- Messages structure: system message contains system_prompt plus assembled context; user message contains the original query.
- Local LLM path: Calls local_llm.create_chat_completion with temperature and max_tokens.
- OpenRouter path: POST to /chat/completions with Authorization and required headers; reads choices[0].message.content.
- OpenAI path: Uses client.chat.completions.create(model, messages).

Parameters:
- temperature and max_tokens are set for local and OpenRouter paths; OpenAI path uses defaults.

**Section sources**
- [querykb_v2.py:274-323](file://querykb_v2.py#L274-L323)

### Query Processing Pipeline
End-to-end flow:
1. Initialize RAG with vector store path and provider settings.
2. Load vector store from JSON.
3. On askAI:
   - Call search to embed query and compute similarity scores.
   - Retrieve top-k chunks.
   - Assemble context with metadata.
   - Build messages and call appropriate LLM backend.
   - Return answer and context.

```mermaid
flowchart TD
Start(["Start askAI"]) --> CheckStore{"Vector store loaded?"}
CheckStore --> |No| Err["Raise ValueError"]
CheckStore --> |Yes| Search["search(query, top_k=k)"]
Search --> EmbedQ["_create_embedding(query)"]
EmbedQ --> Sim["Compute cosine_similarity for all docs"]
Sim --> Sort["Sort by score descending"]
Sort --> TopK["Return top-k (score, text, metadata)"]
TopK --> Assemble["Assemble context with metadata"]
Assemble --> BuildMsg["Build system + user messages"]
BuildMsg --> Gen{"Local LLM?"}
Gen --> |Yes| LocalGen["local_llm.create_chat_completion()"]
Gen --> |No| Provider{"Provider?"}
Provider --> |OpenRouter| ORGen["POST /chat/completions"]
Provider --> |OpenAI| OAGen["client.chat.completions.create()"]
LocalGen --> Return(["Return (answer, context)"])
ORGen --> Return
OAGen --> Return
```

**Diagram sources**
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

**Section sources**
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

### Progress Callbacks
Callbacks are invoked at key stages:
- "Embedding the question locally."
- "Comparing the question embedding with document chunks."
- "Searching the local vector store."
- "Assembling context from N retrieved chunk(s)."
- "Generating the answer with the local LLM/OpenRouter/OpenAI model."

Usage example:
- Implement a callback function that prints or logs progress messages during askAI execution.

**Section sources**
- [querykb_v2.py:203-210](file://querykb_v2.py#L203-L210)
- [querykb_v2.py:257-263](file://querykb_v2.py#L257-L263)
- [querykb_v2.py:284-321](file://querykb_v2.py#L284-L321)

### Error Handling Patterns
- Missing vector store: Raises ValueError with a clear message.
- Unsupported provider: Raises ValueError during initialization.
- HTTP errors: requests.raise_for_status() for OpenRouter embeddings and chat completions.
- Environment configuration: Validates presence of API key; loads from .env if not provided.

**Section sources**
- [querykb_v2.py:66-84](file://querykb_v2.py#L66-L84)
- [querykb_v2.py:199-201](file://querykb_v2.py#L199-L201)
- [querykb_v2.py:252-254](file://querykb_v2.py#L252-L254)
- [querykb_v2.py:129-149](file://querykb_v2.py#L129-L149)
- [querykb_v2.py:293-313](file://querykb_v2.py#L293-L313)

### Performance Metrics Collection
- The RAG module does not include built-in timing or metrics collection.
- To collect metrics:
  - Wrap askAI calls with time.time() or logging to measure total latency.
  - Track progress callback timestamps to break down retrieval vs generation phases.
  - Record similarity score distributions to evaluate retrieval quality.
  - Log token usage and costs from provider responses when available.

**Section sources**
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

### Integration Patterns with OpenRouter and OpenAI
- Embeddings:
  - OpenRouter: Direct POST to /embeddings with Authorization and custom headers.
  - OpenAI: client.embeddings.create(model, input=[text]).
  - Local: local_embedder.encode(text, normalize_embeddings=True).
- Chat completions:
  - OpenRouter: POST to /chat/completions with Authorization and headers.
  - OpenAI: client.chat.completions.create(model, messages).
  - Local: local_llm.create_chat_completion(messages, temperature, max_tokens).

Configuration:
- api_provider determines base URL and client setup.
- embedding_model and chat_model names must match provider-supported models.

**Section sources**
- [querykb_v2.py:66-84](file://querykb_v2.py#L66-L84)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:284-323](file://querykb_v2.py#L284-L323)

### Customization Options
- Similarity thresholds:
  - Not enforced in code; filter results from search by score before passing to askAI.
- Chunk limits:
  - During indexing: VectorStore.chunk_size and chunk_overlap control chunk size and overlap.
  - During querying: Adjust k in askAI to control number of retrieved chunks.
- Prompt templates:
  - Pass a detailed system_prompt to askAI to guide tone, grounding, citation style, and constraints.

Examples:
- See notebook usage for initializing RAG and calling askAI with custom prompts.

**Section sources**
- [VectorStore_v2.py:51-94](file://VectorStore_v2.py#L51-L94)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)
- [AI_Agent_With _DirectAPI.ipynb:637-667](file://AI_Agent_With _DirectAPI.ipynb#L637-L667)

## Dependency Analysis
External dependencies relevant to RAG:
- openai: Client for embeddings and chat completions.
- requests: For direct OpenRouter API calls.
- numpy: For vector math and similarity computation.
- python-dotenv: For environment variable loading.
- tiktoken: Token-based chunking in VectorStore.
- sentence-transformers: Local embeddings (optional).
- llama-cpp-python: Local LLM inference (optional).

```mermaid
graph TB
RAG["querykb_v2.RAG"] --> NP["numpy"]
RAG --> OA["openai.OpenAI"]
RAG --> REQ["requests"]
RAG --> ENV["python-dotenv"]
VS["VectorStore_v2.VectorStore"] --> TK["tiktoken"]
VS --> PDF["PyPDF2"]
VS --> DOCX["python-docx"]
VS --> XLSX["openpyxl"]
VS --> XLS["xlrd"]
VS --> OA
VS --> ENV
```

**Diagram sources**
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)
- [VectorStore_v2.py:23-34](file://VectorStore_v2.py#L23-L34)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)
- [VectorStore_v2.py:23-34](file://VectorStore_v2.py#L23-L34)

## Performance Considerations
- Embedding strategy:
  - Prefer batched embeddings during indexing to minimize API overhead.
  - Normalize embeddings locally when using local embedders to speed up cosine similarity.
- Similarity computation:
  - Consider vectorized numpy operations for large stores.
  - Precompute norms if embeddings are static.
- Retrieval tuning:
  - Tune k to balance context richness vs noise.
  - Apply similarity thresholds to filter low-relevance chunks.
- Generation tuning:
  - Lower temperature for focused answers; increase max_tokens for longer responses.
  - Choose efficient models for faster inference.
- Memory usage:
  - Avoid loading entire vector store into memory if very large; consider sharding or filtering by metadata.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Missing API key:
  - Ensure OPENROUTER_API_KEY or OPENAI_API_KEY is set in .env or passed explicitly.
  - Validate provider selection matches your key.
- Unsupported provider:
  - Only 'openai' and 'openrouter' are supported; update api_provider accordingly.
- Vector store not loaded:
  - Provide a valid vector_store_path and ensure the JSON file exists and is readable.
- HTTP errors:
  - Check network connectivity and API key validity; inspect status codes from requests.raise_for_status().
- Poor retrieval quality:
  - Increase k or lower similarity threshold; refine chunk_size and chunk_overlap during indexing.
- Slow performance:
  - Use local embedder/LLM; optimize batch_size; pre-normalize embeddings; reduce top_k.

Operational tips:
- Use progress callbacks to identify bottlenecks.
- Log similarity score distributions to detect misalignment between query and chunks.
- Validate metadata fields (source, page, sheet, table_index, sheet_index) for accurate context assembly.

**Section sources**
- [querykb_v2.py:66-84](file://querykb_v2.py#L66-L84)
- [querykb_v2.py:199-201](file://querykb_v2.py#L199-L201)
- [querykb_v2.py:252-254](file://querykb_v2.py#L252-L254)
- [querykb_v2.py:129-149](file://querykb_v2.py#L129-L149)
- [querykb_v2.py:293-313](file://querykb_v2.py#L293-L313)
- [README.md:438-473](file://README.md#L438-L473)

## Conclusion
The RAG query interface provides a complete, extensible pipeline for semantic retrieval and context-aware answer generation. It supports both local and hosted models, offers configurable chunking and retrieval parameters, and exposes progress callbacks for observability. By tuning similarity thresholds, chunk sizes, and prompt templates, users can tailor performance and accuracy to their domain needs. Proper error handling and provider integration ensure robust operation across OpenRouter and OpenAI backends.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Example Usage Patterns
- Building vector store:
  - Use VectorStore.extract_save_vector_store to process documents and save JSON index.
- Querying knowledge base:
  - Initialize RAG with vector_store_path and provider settings.
  - Call askAI with system_prompt and optional k; capture answer and context.

Reference examples:
- Notebook demonstrates building and querying the vector store with OpenRouter.

**Section sources**
- [VectorStore_v2.py:397-433](file://VectorStore_v2.py#L397-L433)
- [AI_Agent_With _DirectAPI.ipynb:560-667](file://AI_Agent_With _DirectAPI.ipynb#L560-L667)
- [README.md:276-305](file://README.md#L276-L305)