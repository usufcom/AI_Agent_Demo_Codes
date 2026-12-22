# Local LLM Implementation

<cite>
**Referenced Files in This Document**
- [AI_Agent_With_LocalLLM.ipynb](file://AI_Agent_With_LocalLLM.ipynb)
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
- [requirements.txt](file://requirements.txt)
- [env.example](file://env.example)
- [README.md](file://README.md)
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
This document explains the local LLM implementation that runs entirely on your machine without API keys. It uses GGUF models through llama-cpp-python for inference, sentence-transformers for local embeddings, and a native RAG pipeline to retrieve relevant text and generate grounded answers. The system supports two GGUF chat models (Qwen2.5 0.5B Instruct and TinyLlama 1.1B Chat), two embedding models (TaylorAI/bge-micro-v2 and intfloat/multilingual-e5-small), and offline indexing and querying from documents placed under docs/.

The notebook AI_Agent_With_LocalLLM.ipynb orchestrates model loading, embedding selection, vector store creation, and question answering. VectorStore_v2.py provides native document loading, token-based chunking, batched embedding, and JSON storage. querykb_v2.py implements cosine similarity search and RAG with optional local or hosted backends.

## Project Structure
The local LLM workflow is centered around:
- A Jupyter notebook that loads GGUF models and local embeddings, builds a vector index, and performs RAG queries.
- A native vector store module that reads multiple file formats, chunks text by tokens, embeds locally, and persists results as JSON.
- A native RAG query interface that loads the JSON index, computes similarity, and generates answers using either a local GGUF model or an API provider.

```mermaid
graph TB
subgraph "Notebook"
NB["AI_Agent_With_LocalLLM.ipynb"]
end
subgraph "Local Models"
GGUF["GGUF Chat Model<br/>(Qwen2.5 / TinyLlama)"]
EMB["Local Embedding Model<br/>(bge-micro-v2 or multilingual-e5-small)"]
end
subgraph "Knowledge Base"
DOCS["docs/"]
VSTORE["vectorstore/local_vector_store.json"]
end
subgraph "Modules"
VS["VectorStore_v2.py"]
RAG["querykb_v2.py"]
end
NB --> VS
NB --> RAG
NB --> GGUF
NB --> EMB
VS --> DOCS
VS --> VSTORE
RAG --> VSTORE
RAG --> GGUF
RAG --> EMB
```

**Diagram sources**
- [AI_Agent_With_LocalLLM.ipynb:79-116](file://AI_Agent_With_LocalLLM.ipynb#L79-L116)
- [AI_Agent_With_LocalLLM.ipynb:163-192](file://AI_Agent_With_LocalLLM.ipynb#L163-L192)
- [AI_Agent_With_LocalLLM.ipynb:220-237](file://AI_Agent_With_LocalLLM.ipynb#L220-L237)
- [AI_Agent_With_LocalLLM.ipynb:285-319](file://AI_Agent_With_LocalLLM.ipynb#L285-L319)
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:397-432](file://VectorStore_v2.py#L397-L432)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

**Section sources**
- [README.md:22-39](file://README.md#L22-L39)
- [README.md:169-187](file://README.md#L169-L187)

## Core Components
- Local GGUF inference via llama-cpp-python: Loads a GGUF chat model, configures context window, GPU offloading, threads, and generates responses.
- Local embeddings via sentence-transformers: Downloads and caches an embedding model locally, then encodes texts and queries without network calls after first download.
- Native vector store: Reads PDFs, DOCX, XLSX/XLS, TXT, and JSON; splits text into overlapping token chunks; embeds in batches; saves a JSON index.
- Native RAG query: Loads the JSON index, embeds the query, computes cosine similarity, retrieves top-k chunks, and generates answers using the local GGUF model.

Key configuration points:
- GGUF model path selection between Qwen2.5 0.5B Instruct and TinyLlama 1.1B Chat.
- Embedding model choice between TaylorAI/bge-micro-v2 and intfloat/multilingual-e5-small.
- Chunk size and overlap for balancing context retention and retrieval precision.
- Batch size for efficient embedding creation.

**Section sources**
- [AI_Agent_With_LocalLLM.ipynb:79-116](file://AI_Agent_With_LocalLLM.ipynb#L79-L116)
- [AI_Agent_With_LocalLLM.ipynb:163-192](file://AI_Agent_With_LocalLLM.ipynb#L163-L192)
- [VectorStore_v2.py:51-94](file://VectorStore_v2.py#L51-L94)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [querykb_v2.py:47-91](file://querykb_v2.py#L47-L91)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

## Architecture Overview
The local RAG architecture connects the notebook to the GGUF model, local embeddings, and the JSON vector store. The flow includes model initialization, embedding caching, document ingestion, indexing, retrieval, and answer generation.

```mermaid
sequenceDiagram
participant User as "User"
participant Notebook as "AI_Agent_With_LocalLLM.ipynb"
participant Llama as "llama.cpp Llama"
participant ST as "SentenceTransformer"
participant VS as "VectorStore_v2.py"
participant RAG as "querykb_v2.py"
participant Store as "vectorstore/local_vector_store.json"
User->>Notebook : Run notebook cells
Notebook->>Llama : Initialize GGUF model (Qwen2.5/TinyLlama)
Notebook->>ST : Load or cache embedding model (bge-micro-v2 or multilingual-e5-small)
Notebook->>VS : extract_save_vector_store(docs/, vectorstore/local_vector_store.json)
VS->>Store : Save embeddings + metadata
User->>Notebook : Ask a question
Notebook->>RAG : askAI(query, system_prompt, k=3)
RAG->>Store : Load vector store
RAG->>ST : Embed query locally
RAG->>RAG : Cosine similarity search (top-k)
RAG->>Llama : Create chat completion with context
Llama-->>RAG : Answer text
RAG-->>Notebook : Answer + used_context
Note over Notebook,Llama : Total time includes retrieval and generation
```

**Diagram sources**
- [AI_Agent_With_LocalLLM.ipynb:79-116](file://AI_Agent_With_LocalLLM.ipynb#L79-L116)
- [AI_Agent_With_LocalLLM.ipynb:163-192](file://AI_Agent_With_LocalLLM.ipynb#L163-L192)
- [AI_Agent_With_LocalLLM.ipynb:220-237](file://AI_Agent_With_LocalLLM.ipynb#L220-L237)
- [AI_Agent_With_LocalLLM.ipynb:285-319](file://AI_Agent_With_LocalLLM.ipynb#L285-L319)
- [VectorStore_v2.py:397-432](file://VectorStore_v2.py#L397-L432)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

## Detailed Component Analysis

### Local GGUF Inference with llama-cpp-python
The notebook initializes a GGUF chat model using llama-cpp-python. You select one model path at a time:
- Qwen2.5 0.5B Instruct (qwen2.5-0.5b-instruct-q4_k_m.gguf)
- TinyLlama 1.1B Chat (tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf)

Configuration highlights:
- Context window set to 2048 tokens.
- GPU offloading enabled when supported.
- CPU threads configured for inference.
- Generation limited to a small number of new tokens for quick tests.

```mermaid
flowchart TD
Start(["Initialize Llama"]) --> SelectModel["Select GGUF model path"]
SelectModel --> InitParams["Set n_ctx, n_gpu_layers, n_threads, verbose"]
InitParams --> Prompt["Build prompt"]
Prompt --> Generate["Generate response with max_tokens"]
Generate --> Time["Measure generation time"]
Time --> Output["Format and display result"]
```

**Diagram sources**
- [AI_Agent_With_LocalLLM.ipynb:79-116](file://AI_Agent_With_LocalLLM.ipynb#L79-L116)

**Section sources**
- [AI_Agent_With_LocalLLM.ipynb:79-116](file://AI_Agent_With_LocalLLM.ipynb#L79-L116)

### Local Embeddings with sentence-transformers
Embedding models are selected and cached locally:
- TaylorAI/bge-micro-v2 (small English model)
- intfloat/multilingual-e5-small (multilingual model)

Behavior:
- On first run, the chosen model downloads from Hugging Face and saves under local_llm_models/.
- Subsequent runs load the saved copy with local_files_only=True.
- The same embedding model must be used consistently across indexing and querying.

```mermaid
flowchart TD
Start(["Choose embedding model"]) --> CheckLocal{"Saved config exists?"}
CheckLocal --> |Yes| LoadLocal["Load from local_llm_models/"]
CheckLocal --> |No| Download["Download from Hugging Face"]
Download --> SaveLocal["Save to local_llm_models/"]
SaveLocal --> Ready["Embedding model ready"]
LoadLocal --> Ready
```

**Diagram sources**
- [AI_Agent_With_LocalLLM.ipynb:163-192](file://AI_Agent_With_LocalLLM.ipynb#L163-L192)

**Section sources**
- [AI_Agent_With_LocalLLM.ipynb:163-192](file://AI_Agent_With_LocalLLM.ipynb#L163-L192)

### Native Vector Store Creation
VectorStore_v2.py handles:
- Loading multiple file types from docs/: PDF, DOCX, XLSX/XLS, TXT, JSON.
- Token-based chunking using tiktoken with configurable size and overlap.
- Batched embedding creation using either a local SentenceTransformer or an OpenAI-compatible API.
- Saving a JSON vector store with text, embedding vectors, and metadata.

Important behaviors:
- For intfloat/multilingual-e5-small, passage prompts are prepended during embedding.
- Metadata preserves source filename, page numbers, sheet names, table indices, and content type.
- Errors while loading individual files do not stop processing of other files.

```mermaid
flowchart TD
Start(["extract_save_vector_store"]) --> LoadDocs["load_documents(folder)"]
LoadDocs --> Chunk["chunk_text(doc)"]
Chunk --> Embed["embed_chunks(chunks)"]
Embed --> Save["save_vector_store_local(path)"]
Save --> End(["JSON index created"])
```

**Diagram sources**
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [VectorStore_v2.py:371-396](file://VectorStore_v2.py#L371-L396)
- [VectorStore_v2.py:397-432](file://VectorStore_v2.py#L397-L432)

**Section sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [VectorStore_v2.py:371-396](file://VectorStore_v2.py#L371-L396)
- [VectorStore_v2.py:397-432](file://VectorStore_v2.py#L397-L432)

### Native RAG Query Interface
querykb_v2.py implements:
- Loading the JSON vector store.
- Creating embeddings for queries using either local embeddings or APIs.
- Cosine similarity search to find top-k relevant chunks.
- Assembling context from retrieved chunks and generating answers with a local GGUF model or API providers.

For local mode:
- Provide both local_embedder and local_llm to avoid API requirements.
- Use intfloat/multilingual-e5-small with query prompts prepended.
- Generate answers with temperature and token limits suitable for local models.

```mermaid
sequenceDiagram
participant Client as "Caller"
participant RAG as "RAG.askAI"
participant Search as "RAG.search"
participant Embed as "_create_embedding"
participant LLM as "local_llm.create_chat_completion"
Client->>RAG : askAI(query, system_prompt, k)
RAG->>Search : search(query, top_k=k)
Search->>Embed : _create_embedding(query)
Embed-->>Search : query vector
Search->>Search : cosine_similarity vs all items
Search-->>RAG : top-k (score, text, metadata)
RAG->>RAG : assemble context
RAG->>LLM : create_chat_completion(messages)
LLM-->>RAG : answer
RAG-->>Client : answer, used_context
```

**Diagram sources**
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

**Section sources**
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

## Dependency Analysis
The local LLM approach depends on:
- llama-cpp-python for GGUF inference.
- sentence-transformers for local embeddings.
- tiktoken for token-based chunking.
- numpy for vector math.
- PyPDF2, python-docx, openpyxl, xlrd for document parsing.
- requests and openai for optional API modes (not required for fully local operation).

```mermaid
graph LR
NB["AI_Agent_With_LocalLLM.ipynb"] --> VS["VectorStore_v2.py"]
NB --> RAG["querykb_v2.py"]
VS --> Tik["tiktoken"]
VS --> Numpy["numpy"]
VS --> PDF["PyPDF2"]
VS --> DOCX["python-docx"]
VS --> XLSX["openpyxl"]
VS --> XLS["xlrd"]
RAG --> Numpy
RAG --> Llama["llama-cpp-python"]
RAG --> ST["sentence-transformers"]
```

**Diagram sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [VectorStore_v2.py:23-34](file://VectorStore_v2.py#L23-L34)
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Performance Considerations
- GGUF model selection:
  - Qwen2.5 0.5B Instruct is smaller and faster but less capable than TinyLlama 1.1B Chat.
  - Choose based on available RAM/GPU and desired quality.
- GPU offloading:
  - Set n_gpu_layers to offload layers to GPU when supported.
  - Ensure CUDA/cuDNN compatibility with llama-cpp-python build.
- CPU threads:
  - Tune n_threads to match CPU cores; too many can cause contention.
- Context window:
  - Keep n_ctx aligned with expected prompt length plus generated tokens.
- Embedding model:
  - bge-micro-v2 is lightweight and fast for English-only use cases.
  - multilingual-e5-small supports multiple languages but requires larger memory.
- Chunking:
  - Smaller chunk_size improves precision but increases index size and retrieval overhead.
  - Larger chunk_overlap preserves cross-chunk context at the cost of redundancy.
- Batch size:
  - Increase batch_size to improve throughput if memory allows.
- Retrieval:
  - Adjust k to balance context richness and noise; start with k=3–5.
- Timing:
  - Measure generation time separately from retrieval to identify bottlenecks.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Missing GGUF model:
  - Place the selected GGUF file in local_llm_models/ and update the model path in the notebook.
- Embedding model not found:
  - Ensure the local_llm_models/<model_name>/modules.json exists; otherwise, allow first-run download.
- Permission errors saving vector store:
  - Close any program holding vectorstore/local_vector_store.json and retry.
- No response from local model:
  - Verify n_ctx and max_tokens settings; ensure prompt fits within context window.
- Slow performance:
  - Enable GPU offloading, adjust n_threads, reduce chunk_size, or choose a smaller embedding model.
- API key errors (if using API modes):
  - Confirm .env contains OPENROUTER_API_KEY or OPENAI_API_KEY as needed.

**Section sources**
- [VectorStore_v2.py:371-396](file://VectorStore_v2.py#L371-L396)
- [AI_Agent_With_LocalLLM.ipynb:79-116](file://AI_Agent_With_LocalLLM.ipynb#L79-L116)
- [AI_Agent_With_LocalLLM.ipynb:163-192](file://AI_Agent_With_LocalLLM.ipynb#L163-L192)
- [env.example:1-8](file://env.example#L1-L8)

## Conclusion
This local LLM implementation delivers a complete offline RAG pipeline using GGUF models and local embeddings. By selecting appropriate models, tuning chunking and retrieval parameters, and optimizing hardware usage, you can achieve responsive, grounded answers without relying on external APIs. The native modules provide transparent control over each stage, making it straightforward to adapt the system to different domains and constraints.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Setup Instructions
- Install dependencies:
  - pip install -r requirements.txt
- Prepare models:
  - Place GGUF chat model in local_llm_models/ and select its path in the notebook.
  - Choose an embedding model; the first run downloads and caches it under local_llm_models/.
- Prepare documents:
  - Place PDFs, DOCX, XLSX/XLS, TXT, or JSON files in docs/.
- Build vector store:
  - Run the indexing cell to create vectorstore/local_vector_store.json.
- Ask questions:
  - Run the RAG query cell to retrieve context and generate answers locally.

**Section sources**
- [README.md:22-39](file://README.md#L22-L39)
- [AI_Agent_With_LocalLLM.ipynb:220-237](file://AI_Agent_With_LocalLLM.ipynb#L220-L237)
- [AI_Agent_With_LocalLLM.ipynb:285-319](file://AI_Agent_With_LocalLLM.ipynb#L285-L319)

### Model Selection Summary
- GGUF chat models:
  - Qwen2.5 0.5B Instruct: smaller, faster, good for constrained environments.
  - TinyLlama 1.1B Chat: larger, more capable, higher resource needs.
- Embedding models:
  - TaylorAI/bge-micro-v2: compact, English-focused.
  - intfloat/multilingual-e5-small: multilingual support, slightly heavier.

**Section sources**
- [AI_Agent_With_LocalLLM.ipynb:79-116](file://AI_Agent_With_LocalLLM.ipynb#L79-L116)
- [AI_Agent_With_LocalLLM.ipynb:163-192](file://AI_Agent_With_LocalLLM.ipynb#L163-L192)

### Configuration Reference
- Vector store parameters:
  - chunk_size: tokens per chunk (default varies by usage).
  - chunk_overlap: token overlap between chunks.
  - batch_size: embeddings processed per batch.
- Model parameters:
  - temperature: controls randomness.
  - max_tokens: maximum response length.

**Section sources**
- [README.md:372-384](file://README.md#L372-L384)