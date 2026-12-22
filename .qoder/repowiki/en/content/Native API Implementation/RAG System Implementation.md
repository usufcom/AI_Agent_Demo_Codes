# RAG System Implementation

<cite>
**Referenced Files in This Document**
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
- [README.md](file://README.md)
- [requirements.txt](file://requirements.txt)
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
- [AI_Agent_With_LocalLLM.ipynb](file://AI_Agent_With_LocalLLM.ipynb)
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
This document explains the custom Retrieval-Augmented Generation (RAG) system implemented with two core modules:
- VectorStore_v2.py: Loads documents, chunks text, creates embeddings, and persists a JSON vector store.
- querykb_v2.py: Loads the vector store, performs cosine similarity search, assembles context, and integrates with LLMs for context-aware answers.

The system supports multiple file formats (PDF, DOCX, Excel, TXT, JSON), token-based chunking with configurable size and overlap, batched embedding creation, and both API-based and local embedding/LLM backends. It is designed to be minimal, transparent, and easy to customize.

## Project Structure
At a high level, the RAG pipeline consists of:
- Indexing phase: Load documents from a folder, chunk them, embed them, and save to a JSON vector store.
- Query phase: Load the vector store, embed the query, retrieve top-k relevant chunks by cosine similarity, assemble context, and generate an answer using an LLM.

```mermaid
graph TB
A["Documents Folder<br/>PDF, DOCX, XLSX, XLS, TXT, JSON"] --> B["VectorStore.load_documents()"]
B --> C["VectorStore.chunk_text()"]
C --> D["VectorStore.embed_chunks()"]
D --> E["VectorStore.save_vector_store_local()"]
E --> F["vectorstore/*.json"]
F --> G["RAG.load_vector_store_local()"]
G --> H["RAG.search()"]
H --> I["RAG.cosine_similarity()"]
I --> J["Top-k Chunks"]
J --> K["RAG.askAI() Context Assembly"]
K --> L["LLM Integration<br/>OpenRouter / OpenAI / Local GGUF"]
L --> M["Answer + Used Context"]
```

**Diagram sources**
- [VectorStore_v2.py:95-433](file://VectorStore_v2.py#L95-L433)
- [querykb_v2.py:92-324](file://querykb_v2.py#L92-L324)

**Section sources**
- [README.md:169-187](file://README.md#L169-L187)

## Core Components
- VectorStore: Handles document ingestion, token-based chunking, embedding creation (local or via API), and JSON persistence.
- RAG: Loads a persisted vector store, computes query embeddings, performs cosine similarity search, assembles context, and calls an LLM for answering.

Key capabilities:
- Multi-format document loading with metadata preservation.
- Token-based chunking using tiktoken with configurable size and overlap.
- Batched embedding creation for efficiency.
- Cosine similarity retrieval and context assembly.
- Flexible LLM integration (OpenRouter, OpenAI, or local GGUF).

**Section sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)

## Architecture Overview
The RAG architecture separates indexing and querying into two classes that communicate through a JSON vector store. The indexing path uses either a local SentenceTransformer-compatible embedder or an OpenAI-compatible API. The query path mirrors this flexibility and adds chat completion via OpenRouter/OpenAI or a local GGUF model.

```mermaid
classDiagram
class VectorStore {
+client
+local_embedder
+chunk_size
+chunk_overlap
+batch_size
+embedding_model
+load_documents(folder_path) Dict[]
+chunk_text(doc) Dict[]
+embed_chunks(chunks) Dict[]
+save_vector_store_local(embeddings, path) void
+extract_save_vector_store(kb_folder, path) void
}
class RAG {
+api_provider
+api_key
+client
+local_embedder
+local_llm
+embedding_model
+chat_model
+vector_store
+load_vector_store_local(path) list
+search(query, top_k, progress_callback) list
+askAI(query, system_prompt, k, progress_callback) tuple
+cosine_similarity(a, b) float
-_create_embedding(text) list
}
VectorStore --> "creates" RAG : "JSON vector store"
```

**Diagram sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:95-433](file://VectorStore_v2.py#L95-L433)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:114-324](file://querykb_v2.py#L114-L324)

## Detailed Component Analysis

### VectorStore: Document Processing, Chunking, Embedding, Persistence
Responsibilities:
- Load documents from a folder and standardize content plus metadata.
- Split text into overlapping chunks using tiktoken tokens.
- Create embeddings in batches using either a local embedder or an OpenAI-compatible API.
- Persist embeddings, text, and metadata to a JSON file.

Supported formats and behavior:
- PDF: Page-by-page extraction with page numbers.
- DOCX: Paragraphs and tables extracted separately; table rows joined with pipe separators.
- XLSX/XLS: Sheet-by-sheet conversion to text; sheet names or indices preserved.
- TXT: Direct text extraction.
- JSON: Converted to string representation.

Chunking strategy:
- Uses cl100k_base encoding for consistent tokenization across languages.
- Configurable chunk_size and chunk_overlap ensure context continuity at boundaries.

Embedding strategies:
- Local embedder: Supports models like intfloat/multilingual-e5 with special prompt prefix handling.
- API embedder: Batches requests to minimize overhead; preserves original metadata.

Persistence:
- Saves to UTF-8 JSON with human-readable formatting.
- Creates directories if needed and handles permission errors gracefully.

```mermaid
flowchart TD
Start(["Start extract_save_vector_store"]) --> LoadDocs["Load documents from folder"]
LoadDocs --> ForEachDoc{"For each document"}
ForEachDoc --> |Yes| Chunk["Chunk text with tiktoken"]
Chunk --> Embed["Create embeddings (local or API)"]
Embed --> Collect["Collect all embeddings"]
Collect --> ForEachDoc
ForEachDoc --> |No| Save["Save vector store to JSON"]
Save --> End(["Done"])
```

**Diagram sources**
- [VectorStore_v2.py:397-433](file://VectorStore_v2.py#L397-L433)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [VectorStore_v2.py:371-396](file://VectorStore_v2.py#L371-L396)

Practical usage examples:
- Creating a vector store with API embeddings and saving to JSON.
- Creating a vector store with a local embedder and saving to JSON.

Code snippet paths:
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

### RAG: Similarity Search, Context Assembly, LLM Integration
Responsibilities:
- Load a previously created JSON vector store.
- Compute query embeddings using the same backend used during indexing.
- Perform cosine similarity search over stored embeddings.
- Assemble context from retrieved chunks with source metadata.
- Generate answers via OpenRouter, OpenAI, or a local GGUF model.

Search algorithm:
- Computes cosine similarity between query embedding and each stored embedding.
- Returns top-k results sorted by similarity score.

Context assembly:
- Combines retrieved chunks into a single context string, including source labels (filename, page/sheet/table index).

LLM integration:
- Local GGUF: Uses llama-cpp-python compatible chat interface.
- OpenRouter: Direct HTTP request to OpenRouter chat completions endpoint.
- OpenAI: Uses OpenAI client chat.completions.

```mermaid
sequenceDiagram
participant User as "User"
participant RAG as "RAG"
participant Store as "Vector Store JSON"
participant Embed as "Embedding Backend"
participant LLM as "LLM Backend"
User->>RAG : askAI(query, system_prompt, k)
RAG->>Store : load_vector_store_local(path)
RAG->>Embed : _create_embedding(query)
RAG->>RAG : search(query, top_k=k)
RAG->>RAG : cosine_similarity(query_emb, item.embedding)
RAG->>RAG : assemble_context(retrieved_docs)
RAG->>LLM : chat completion (messages with context)
LLM-->>RAG : response text
RAG-->>User : answer, used_context
```

**Diagram sources**
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

Practical usage examples:
- Querying the knowledge base with API-based embeddings and chat completion.
- Querying with local embedder and local GGUF model.

Code snippet paths:
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

**Section sources**
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

## Dependency Analysis
External dependencies are declared in requirements.txt and imported within the modules:
- Environment management: python-dotenv
- HTTP requests: requests
- OpenAI client: openai
- Numerical operations: numpy
- Tokenization: tiktoken
- Document processing: PyPDF2, python-docx, openpyxl, xlrd
- Optional local inference/embedding: llama-cpp-python, sentence-transformers
- LangChain ecosystem (used by other notebooks, not required by these modules)

Coupling and cohesion:
- VectorStore depends on document loaders and embedding backends; it is cohesive around indexing.
- RAG depends on VectorStore’s output format and embedding/LLM backends; it is cohesive around querying.
- Both modules share configuration patterns for API providers and environment variables.

Potential circular dependencies:
- None detected between VectorStore and RAG; they communicate via JSON files.

Integration points:
- OpenRouter and OpenAI APIs for embeddings and chat completions.
- Local SentenceTransformer-compatible embedders and GGUF chat models.

```mermaid
graph LR
VS["VectorStore_v2.py"] --> Deps1["tiktoken, numpy, openai,<br/>PyPDF2, python-docx,<br/>openpyxl, xlrd"]
RAG["querykb_v2.py"] --> Deps2["numpy, openai, requests,<br/>python-dotenv"]
VS --> JSON["vectorstore/*.json"]
RAG --> JSON
```

**Diagram sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [VectorStore_v2.py:23-34](file://VectorStore_v2.py#L23-L34)
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [VectorStore_v2.py:23-34](file://VectorStore_v2.py#L23-L34)
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)

## Performance Considerations
- Token-based chunking: Using tiktoken ensures consistent chunk sizes across languages and reduces fragmentation. Larger chunk_size increases context but may dilute relevance; smaller chunk_size improves precision but requires more retrieval steps.
- Overlap: chunk_overlap maintains boundary context; too much overlap increases redundancy and storage; too little risks losing cross-chunk context.
- Batched embeddings: Processing in batches reduces API overhead and improves throughput. Adjust batch_size based on memory and API rate limits.
- Cosine similarity: Computed per query against all stored embeddings; for very large stores, consider pre-normalizing vectors and using optimized libraries (e.g., FAISS) if needed.
- LLM parameters: temperature controls randomness; lower values produce more focused answers. max_tokens should match expected answer length.
- Local vs API: Local embedders and GGUF models remove network latency and API costs but require sufficient CPU/GPU resources.

Optimization strategies:
- Tune chunk_size and chunk_overlap for your domain (notebooks demonstrate 500/50 and 300/40 configurations).
- Use appropriate embedding models for multilingual corpora (e.g., multilingual-e5).
- Increase batch_size where possible to reduce API calls.
- Cache frequently used queries or reuse vector stores across sessions.
- Monitor token usage and adjust max_tokens to balance cost and quality.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Missing API key: Ensure OPENROUTER_API_KEY or OPENAI_API_KEY is set in .env or passed explicitly. The modules raise clear ValueError messages when keys are missing.
- Unsupported API provider: Only 'openai' and 'openrouter' are supported; verify initialization parameters.
- Permission errors when saving vector store: Ensure write permissions to the target directory and that the file is not locked by another program.
- File format issues: Verify that documents are readable and in supported formats; errors are logged per file without halting the pipeline.
- Model compatibility: When using local embedders, ensure the model matches expectations (e.g., multilingual-e5 requires query prefix).
- Function calling limitations: Some free models have limited function calling support; switch models if encountering errors.

Operational tips:
- Use progress callbacks to monitor RAG stages (embedding, comparing, assembling context, generating answer).
- Inspect used_context to understand which chunks contributed to the answer.
- Validate that the embedding model used for queries matches the one used during indexing.

**Section sources**
- [VectorStore_v2.py:51-94](file://VectorStore_v2.py#L51-L94)
- [VectorStore_v2.py:371-396](file://VectorStore_v2.py#L371-L396)
- [querykb_v2.py:47-91](file://querykb_v2.py#L47-L91)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)
- [README.md:438-473](file://README.md#L438-L473)

## Conclusion
The custom RAG system provides a transparent, flexible pipeline for building domain-specific question answering. VectorStore_v2.py handles robust document ingestion, token-based chunking, and efficient embedding creation with JSON persistence. querykb_v2.py offers cosine similarity search, context assembly, and multi-backend LLM integration. With configurable chunking, batched embeddings, and both API and local backends, the system balances performance, cost, and control. The included notebooks demonstrate practical usage for both cloud and local deployments.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Practical Examples

- Create a vector store with API embeddings:
  - Initialize VectorStore with api_provider, api_key, embedding_model, chunk_size, chunk_overlap.
  - Call extract_save_vector_store with docs folder and output JSON path.
  - Code snippet path: [VectorStore_v2.py:397-433](file://VectorStore_v2.py#L397-L433)
  - Notebook example: [AI_Agent_With _DirectAPI.ipynb:543-563](file://AI_Agent_With _DirectAPI.ipynb#L543-L563)

- Create a vector store with local embedder:
  - Pass local_embedder to VectorStore and configure embedding_model accordingly.
  - Call extract_save_vector_store to persist the index.
  - Code snippet path: [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
  - Notebook example: [AI_Agent_With_LocalLLM.ipynb:222-237](file://AI_Agent_With_LocalLLM.ipynb#L222-L237)

- Query the knowledge base with API-based chat:
  - Initialize RAG with vector_store_path, api_provider, api_key, embedding_model, chat_model.
  - Call askAI with system_prompt and user query; optionally set k and progress_callback.
  - Code snippet path: [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)
  - Notebook example: [AI_Agent_With _DirectAPI.ipynb:638-668](file://AI_Agent_With _DirectAPI.ipynb#L638-L668)

- Query with local embedder and local GGUF model:
  - Initialize RAG with vector_store_path, embedding_model, local_embedder, local_llm.
  - Call askAI with system_prompt, user query, k, and progress_callback.
  - Code snippet path: [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)
  - Notebook example: [AI_Agent_With_LocalLLM.ipynb:285-320](file://AI_Agent_With_LocalLLM.ipynb#L285-L320)

### Configuration Reference

- VectorStore parameters:
  - api_provider: 'openai' or 'openrouter'
  - api_key: Provider API key (or loaded from .env)
  - embedding_model: Embedding model identifier
  - chunk_size: Maximum tokens per chunk
  - chunk_overlap: Token overlap between chunks
  - batch_size: Number of texts per embedding batch
  - local_embedder: Optional local embedder instance

- RAG parameters:
  - vector_store_path: Path to JSON vector store
  - api_provider: 'openai' or 'openrouter'
  - api_key: Provider API key (or loaded from .env)
  - embedding_model: Embedding model identifier (must match indexing)
  - chat_model: Chat model identifier
  - local_embedder: Optional local embedder instance
  - local_llm: Optional local GGUF chat model instance

**Section sources**
- [VectorStore_v2.py:51-94](file://VectorStore_v2.py#L51-L94)
- [querykb_v2.py:47-91](file://querykb_v2.py#L47-L91)
- [README.md:372-384](file://README.md#L372-L384)