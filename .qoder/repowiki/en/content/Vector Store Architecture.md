# Vector Store Architecture

<cite>
**Referenced Files in This Document**
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
- [README.md](file://README.md)
- [requirements.txt](file://requirements.txt)
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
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
This document provides comprehensive architectural documentation for the custom vector store implementation used to build a Retrieval-Augmented Generation (RAG) system. It explains the end-to-end pipeline from document ingestion to query response, including supported formats, text chunking strategies, embedding creation via OpenRouter and OpenAI providers, JSON-based vector storage, cosine similarity search, and progress callbacks. It also outlines extension points for adding new document formats or embedding providers, along with performance optimization, batch processing, and memory management considerations.

## Project Structure
The RAG system is implemented using two core Python modules:
- VectorStore_v2.py: Native vector store creation, document loading, chunking, embedding, and JSON persistence.
- querykb_v2.py: Query interface implementing cosine similarity search and context-aware answer generation.

```mermaid
graph TB
subgraph "Ingestion"
VS["VectorStore<br/>load_documents()<br/>chunk_text()<br/>embed_chunks()"]
end
subgraph "Storage"
JSON["vectorstore/vector_store.json"]
end
subgraph "Query"
RAG["RAG<br/>search()<br/>askAI()"]
end
subgraph "Providers"
OR["OpenRouter Embeddings/Chat"]
OA["OpenAI Embeddings/Chat"]
end
VS --> JSON
RAG --> JSON
RAG --> OR
RAG --> OA
VS --> OR
VS --> OA
```

**Diagram sources**
- [VectorStore_v2.py:36-433](file://VectorStore_v2.py#L36-L433)
- [querykb_v2.py:31-324](file://querykb_v2.py#L31-L324)

**Section sources**
- [README.md:169-187](file://README.md#L169-L187)

## Core Components
- VectorStore: Handles multi-format document loading, token-based chunking, batched embedding creation (local or API), and JSON persistence.
- RAG: Loads the JSON vector store, embeds queries, performs cosine similarity search, assembles context, and generates answers via local LLM or API chat models.

Key responsibilities:
- Document ingestion: PDF, DOCX, Excel (.xlsx/.xls), TXT, JSON.
- Chunking: Token-based splitting with configurable overlap.
- Embedding: Batched embeddings via OpenRouter or OpenAI; optional local SentenceTransformer support.
- Storage: Human-readable JSON with metadata preservation.
- Search: Cosine similarity retrieval with top-k selection.
- Answering: Context assembly and LLM call with progress callbacks.

**Section sources**
- [VectorStore_v2.py:36-433](file://VectorStore_v2.py#L36-L433)
- [querykb_v2.py:31-324](file://querykb_v2.py#L31-L324)

## Architecture Overview
The system implements a classic RAG architecture with native components:
- Ingestion pipeline: load_documents → chunk_text → embed_chunks → save_vector_store_local.
- Query pipeline: load_vector_store_local → _create_embedding → cosine_similarity search → askAI.

```mermaid
sequenceDiagram
participant User as "User"
participant VS as "VectorStore"
participant Provider as "Embedding Provider"
participant Store as "JSON Vector Store"
participant RAG as "RAG"
participant Chat as "LLM Provider"
Note over User,VS : Build Phase
User->>VS : extract_save_vector_store(kb_folder, path)
VS->>VS : load_documents(folder_path)
VS->>VS : chunk_text(doc)
VS->>Provider : create embeddings (batched)
Provider-->>VS : vectors
VS->>Store : save_vector_store_local(embeddings, path)
Note over User,RAG : Query Phase
User->>RAG : askAI(query, system_prompt, k)
RAG->>Store : load_vector_store_local(path)
RAG->>RAG : search(query, top_k=k)
RAG->>Provider : _create_embedding(query)
Provider-->>RAG : query vector
RAG->>RAG : cosine_similarity vs all items
RAG->>Chat : generate answer with context
Chat-->>RAG : AI response
RAG-->>User : answer + context
```

**Diagram sources**
- [VectorStore_v2.py:95-433](file://VectorStore_v2.py#L95-L433)
- [querykb_v2.py:92-324](file://querykb_v2.py#L92-L324)

## Detailed Component Analysis

### VectorStore Class
Responsibilities:
- Initialize provider client (OpenRouter/OpenAI) or use a local embedder.
- Load documents from a folder across multiple formats.
- Split text into overlapping chunks using tiktoken.
- Create embeddings in batches for efficiency.
- Persist embeddings to a JSON file with metadata.

```mermaid
classDiagram
class VectorStore {
-client
-local_embedder
-chunk_size : int
-chunk_overlap : int
-batch_size : int
-embedding_model : str
+__init__(api_provider, api_key, embedding_model, chunk_size, chunk_overlap, batch_size, local_embedder)
+load_documents(folder_path) Dict[]
+chunk_text(doc) Dict[]
+embed_chunks(chunks) Dict[]
+save_vector_store_local(embeddings, vector_store_path) void
+extract_save_vector_store(kb_folder, vector_store_path) void
}
```

**Diagram sources**
- [VectorStore_v2.py:36-433](file://VectorStore_v2.py#L36-L433)

Key behaviors:
- Multi-format loaders:
  - PDF: per-page extraction with page numbers.
  - DOCX: paragraphs and tables separately.
  - XLSX/XLS: sheet-by-sheet conversion to pipe-separated rows.
  - TXT: raw text.
  - JSON: serialized string representation.
- Chunking:
  - Uses tiktoken cl100k_base encoding.
  - Configurable chunk_size and chunk_overlap.
  - Preserves original metadata per chunk.
- Embeddings:
  - Local embedder path supports special prefix handling for certain multilingual models.
  - API path uses batched requests to reduce overhead.
- Persistence:
  - UTF-8 JSON with indentation for readability.
  - Directory auto-creation.

**Section sources**
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)

### RAG Class
Responsibilities:
- Load JSON vector store.
- Create query embeddings via local embedder or API.
- Compute cosine similarity against stored embeddings.
- Assemble context from retrieved chunks.
- Generate answers via local LLM or API chat completions.
- Provide progress callbacks during search and generation.

```mermaid
classDiagram
class RAG {
-api_provider : str
-api_key : str
-client
-local_embedder
-local_llm
-vector_store : list
-embedding_model : str
-chat_model : str
+__init__(vector_store_path, api_provider, api_key, embedding_model, chat_model, local_embedder, local_llm)
+load_vector_store_local(vector_store_path) list
+_create_embedding(text) list
+cosine_similarity(a, b) float
+search(query, top_k=3, progress_callback) list
+askAI(query, system_prompt, k=5, progress_callback) tuple
}
```

**Diagram sources**
- [querykb_v2.py:31-324](file://querykb_v2.py#L31-L324)

Key behaviors:
- Embedding creation:
  - Local embedder path normalizes embeddings and prefixes queries for specific models.
  - OpenRouter direct HTTP request path with required headers.
  - OpenAI client path via SDK.
- Similarity search:
  - Computes cosine similarity between query vector and each stored item’s embedding.
  - Returns top-k results sorted by similarity score.
- Answer generation:
  - Builds a prompt combining system instructions and retrieved context.
  - Supports local LLM or OpenRouter/OpenAI chat endpoints.
  - Emits progress messages through callback when provided.

**Section sources**
- [querykb_v2.py:92-150](file://querykb_v2.py#L92-L150)
- [querykb_v2.py:151-224](file://querykb_v2.py#L151-L224)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

### Data Flow Diagrams

#### Ingestion Pipeline
```mermaid
flowchart TD
Start(["Start"]) --> LoadDocs["Load Documents<br/>PDF/DOCX/XLSX/XLS/TXT/JSON"]
LoadDocs --> Chunk["Token-based Chunking<br/>with overlap"]
Chunk --> Embed["Batched Embeddings<br/>Local or API"]
Embed --> Save["Save JSON Vector Store"]
Save --> End(["End"])
```

**Diagram sources**
- [VectorStore_v2.py:95-433](file://VectorStore_v2.py#L95-L433)

#### Query Pipeline
```mermaid
flowchart TD
QStart(["Query"]) --> LoadStore["Load JSON Vector Store"]
LoadStore --> EmbedQ["Create Query Embedding"]
EmbedQ --> Sim["Cosine Similarity vs All Items"]
Sim --> TopK["Select Top-K Results"]
TopK --> Context["Assemble Context"]
Context --> Gen["Generate Answer<br/>Local LLM or API"]
Gen --> QEnd(["Answer + Context"])
```

**Diagram sources**
- [querykb_v2.py:92-324](file://querykb_v2.py#L92-L324)

### Extension Points
- Adding new document formats:
  - Extend load_documents with additional file type checks and parsers.
  - Ensure metadata includes source and content-type hints.
- Adding new embedding providers:
  - Implement a new branch in embed_chunks and _create_embedding to route to the provider.
  - Maintain consistent output format: list of vectors aligned with input texts.
- Adding new similarity metrics:
  - Replace or augment cosine_similarity with alternative metrics if needed.
- Progress callbacks:
  - Use Optional[Callable[[str], None]] to report stages during search and generation.

**Section sources**
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [querykb_v2.py:114-150](file://querykb_v2.py#L114-L150)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

## Dependency Analysis
External dependencies include environment management, HTTP requests, OpenAI SDK, numerical operations, tokenization, and document parsing libraries.

```mermaid
graph LR
A["VectorStore_v2.py"] --> B["python-dotenv"]
A --> C["openai"]
A --> D["numpy"]
A --> E["tiktoken"]
A --> F["PyPDF2"]
A --> G["python-docx"]
A --> H["openpyxl"]
A --> I["xlrd"]
J["querykb_v2.py"] --> K["requests"]
J --> L["openai"]
J --> M["numpy"]
J --> N["python-dotenv"]
```

**Diagram sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [VectorStore_v2.py:23-34](file://VectorStore_v2.py#L23-L34)
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Performance Considerations
- Batched embeddings:
  - Reduces API overhead by grouping texts into batches.
  - Tune batch_size based on model limits and throughput requirements.
- Token-based chunking:
  - Ensures consistent chunk sizes across languages and text types.
  - Overlap preserves context at chunk boundaries; tune overlap to balance recall and redundancy.
- Memory management:
  - Process documents sequentially to avoid holding large structures in memory.
  - For very large corpora, consider streaming or sharding the vector store.
- Similarity computation:
  - Cosine similarity computed with numpy for efficiency.
  - For extremely large stores, consider approximate nearest neighbor indexes (e.g., FAISS) for faster retrieval.
- Provider selection:
  - OpenRouter offers access to multiple models; ensure correct base_url and headers.
  - OpenAI SDK simplifies calls but may have different rate limits and costs.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- API key not found:
  - Ensure .env contains OPENROUTER_API_KEY or OPENAI_API_KEY depending on provider.
  - Validate keys are valid and not expired.
- Unsupported provider:
  - Choose 'openai' or 'openrouter'.
- Permission errors saving vector store:
  - Ensure write permissions to the target directory and that the file is not locked by another program.
- Import errors:
  - Install dependencies from requirements.txt.
- Function calling limitations:
  - Some free models have limited function calling support; switch models if necessary.

**Section sources**
- [VectorStore_v2.py:65-88](file://VectorStore_v2.py#L65-L88)
- [VectorStore_v2.py:371-396](file://VectorStore_v2.py#L371-L396)
- [querykb_v2.py:61-84](file://querykb_v2.py#L61-L84)
- [README.md:438-473](file://README.md#L438-L473)

## Conclusion
The custom vector store implementation provides a complete, native RAG pipeline with robust document ingestion, token-based chunking, flexible embedding creation, and efficient JSON storage. The query interface leverages cosine similarity for semantic retrieval and integrates seamlessly with both local and hosted LLMs. With clear extension points, the system can be adapted to new formats and providers while maintaining performance and usability.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Usage Examples
- Building the vector store:
  - Initialize VectorStore with provider and parameters, then call extract_save_vector_store to process docs and persist the store.
- Querying the knowledge base:
  - Initialize RAG with the saved vector store path and provider settings, then call askAI with a system prompt and user question.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:543-563](file://AI_Agent_With _DirectAPI.ipynb#L543-L563)
- [AI_Agent_With _DirectAPI.ipynb:638-668](file://AI_Agent_With _DirectAPI.ipynb#L638-L668)