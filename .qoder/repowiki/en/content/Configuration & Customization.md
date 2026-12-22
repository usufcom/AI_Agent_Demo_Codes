# Configuration & Customization

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [env.example](file://env.example)
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
- [requirements.txt](file://requirements.txt)
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
- [Ai_Agent_with_Langchain.ipynb](file://Ai_Agent_with_Langchain.ipynb)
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
This document provides comprehensive configuration and customization guidance for the AI Agent Demo project. It covers environment variables, model selection across all three implementation approaches (native API, LangChain, and local LLM), vector store parameters, embedding provider options, extension points for custom loaders and tools, performance tuning, and production deployment considerations. The goal is to help you configure, optimize, and extend the system reliably.

## Project Structure
The project includes three notebooks demonstrating different approaches:
- Native OpenRouter API with custom RAG classes
- LangChain framework with FAISS vector store
- Local GGUF inference and local embeddings

Supporting modules provide native vector store creation and querying.

```mermaid
graph TB
subgraph "Notebooks"
A["Native API Notebook<br/>AI_Agent_With _DirectAPI.ipynb"]
B["LangChain Notebook<br/>Ai_Agent_with_Langchain.ipynb"]
C["Local LLM Notebook<br/>AI_Agent_With_LocalLLM.ipynb"]
end
subgraph "Core Modules"
D["VectorStore_v2.py"]
E["querykb_v2.py"]
end
subgraph "Config & Data"
F[".env (from env.example)"]
G["requirements.txt"]
H["docs/ (documents)"]
I["vectorstore/ (JSON or FAISS)"]
end
A --> D
A --> E
B --> I
C --> H
A --> F
B --> F
C --> F
A --> G
B --> G
C --> G
```

**Diagram sources**
- [README.md:169-187](file://README.md#L169-L187)
- [VectorStore_v2.py:1-21](file://VectorStore_v2.py#L1-L21)
- [querykb_v2.py:1-20](file://querykb_v2.py#L1-L20)

**Section sources**
- [README.md:169-187](file://README.md#L169-L187)

## Core Components
- VectorStore_v2.py: Native vector store builder supporting multiple file formats, token-based chunking, batched embeddings via OpenAI-compatible APIs or local SentenceTransformer models, and JSON persistence.
- querykb_v2.py: Native RAG query interface that loads a JSON vector store, performs cosine similarity search, and generates answers using either local LLMs or OpenRouter/OpenAI chat endpoints.
- Notebooks: Provide three distinct usage patterns and configuration styles.

Key configuration surfaces:
- Environment variables for API keys
- Model selection parameters (temperature, max_tokens, model names)
- Vector store parameters (chunk_size, chunk_overlap, batch_size)
- Embedding model selection (OpenAI/OpenRouter vs local SentenceTransformer)

**Section sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)

## Architecture Overview
The system supports two primary RAG pipelines:
- Native pipeline: Documents → VectorStore_v2.py → JSON vector store → querykb_v2.py → answer generation
- LangChain pipeline: PDFs → LangChain loaders/splitters → FAISS index → LCEL chain → answer generation
- Local pipeline: GGUF model + local embeddings → local vector index → local answer generation

```mermaid
sequenceDiagram
participant U as "User"
participant VS as "VectorStore_v2.VectorStore"
participant QS as "querykb_v2.RAG"
participant OA as "OpenAI/OpenRouter API"
participant LL as "Local LLM (llama.cpp)"
U->>VS : extract_save_vector_store(docs, path)
VS->>VS : load_documents()
VS->>VS : chunk_text()
VS->>OA : embeddings.create(model, input)
OA-->>VS : vectors
VS->>VS : save_vector_store_local(path)
U->>QS : askAI(query, system_prompt)
QS->>QS : search(query, top_k)
QS->>OA : embeddings.create(model, input)
OA-->>QS : query vector
QS->>QS : cosine_similarity()
QS->>LL : create_chat_completion(messages, temp, tokens) OR OA : chat.completions
LL-->>U : Answer
OA-->>U : Answer
```

**Diagram sources**
- [VectorStore_v2.py:397-433](file://VectorStore_v2.py#L397-L433)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

## Detailed Component Analysis

### Environment Variables and Validation
- OPENROUTER_API_KEY: Required when using OpenRouter for embeddings or chat completions. Loaded from .env if not provided explicitly.
- OPENAI_API_KEY: Required when using OpenAI directly for embeddings or chat completions.
- Validation: If neither explicit api_key nor environment variable is found, initialization raises an error indicating the missing key.

Notes:
- The example env file shows OPENROUTER_API_KEY; ensure your .env matches the exact variable name used by code.
- Some notebooks reference OPENROUTER_ETIIAC_API_KEY; align your .env variable name accordingly.

**Section sources**
- [env.example:1-8](file://env.example#L1-L8)
- [VectorStore_v2.py:67-87](file://VectorStore_v2.py#L67-L87)
- [querykb_v2.py:66-83](file://querykb_v2.py#L66-L83)
- [Ai_Agent_with_Langchain.ipynb:122-128](file://Ai_Agent_with_Langchain.ipynb#L122-L128)

### Model Selection Parameters Across Approaches

#### Native API Approach
- Chat model: Configured per request (e.g., google/gemini-2.5-flash-lite).
- Temperature: Controls randomness; default examples use low values for focused responses.
- Max tokens: Limits response length; defaults vary by notebook.

#### LangChain Approach
- Chat model: ChatOpenRouter(model=..., temperature=...)
- App attribution: app_url and app_title map to OpenRouter headers.
- Temperature: Set on ChatOpenRouter instance.

#### Local LLM Approach
- GGUF model: Selected by model_path; context window and GPU offloading configured at initialization.
- Generation parameters: max_tokens set per call; n_ctx controls context size.

Recommendations:
- Use lower temperature for factual Q&A; increase for creative tasks.
- Tune max_tokens based on expected answer length.
- For local GGUF, adjust n_ctx and n_threads according to hardware.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:82-96](file://AI_Agent_With _DirectAPI.ipynb#L82-L96)
- [Ai_Agent_with_Langchain.ipynb:142-148](file://Ai_Agent_with_Langchain.ipynb#L142-L148)
- [AI_Agent_With_LocalLLM.ipynb:85-91](file://AI_Agent_With_LocalLLM.ipynb#L85-L91)
- [AI_Agent_With_LocalLLM.ipynb:100-103](file://AI_Agent_With_LocalLLM.ipynb#L100-L103)

### Vector Store Customization
- chunk_size: Maximum tokens per chunk. Defaults differ between code and notebooks.
- chunk_overlap: Token overlap between chunks to preserve context.
- batch_size: Number of texts embedded per API call (native only).

Guidance:
- Larger chunk_size reduces number of chunks but may dilute relevance; smaller improves precision but increases retrieval overhead.
- chunk_overlap helps maintain continuity across chunk boundaries.
- batch_size balances throughput and memory/API limits.

**Section sources**
- [VectorStore_v2.py:51-63](file://VectorStore_v2.py#L51-L63)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [README.md:372-377](file://README.md#L372-L377)

### Embedding Model Selection and Providers
- OpenAI/OpenRouter embeddings: Default model openai/text-embedding-3-small via OpenAI client or OpenRouter base URL.
- Local embeddings: SentenceTransformer models such as TaylorAI/bge-micro-v2 or intfloat/multilingual-e5-small.
- Provider-specific behavior:
  - OpenRouter uses direct HTTP requests for embeddings and chat completions.
  - OpenAI uses the OpenAI SDK client.
  - Local embedder bypasses API calls entirely.

Customization tips:
- Choose multilingual e5 for cross-language corpora.
- Use bge-micro-v2 for small English datasets.
- Ensure consistent embedding model between indexing and querying.

**Section sources**
- [VectorStore_v2.py:51-94](file://VectorStore_v2.py#L51-L94)
- [VectorStore_v2.py:327-369](file://VectorStore_v2.py#L327-L369)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [AI_Agent_With_LocalLLM.ipynb:169-192](file://AI_Agent_With_LocalLLM.ipynb#L169-L192)

### Extending the System

#### Custom Document Loaders
- VectorStore_v2.load_documents supports PDF, DOCX, TXT, JSON, XLSX, XLS.
- To add new formats:
  - Extend load_documents with additional file type checks.
  - Extract text into the standardized dict format with page_content and metadata.
  - Preserve source and structural metadata for traceability.

#### Custom Embedding Providers
- Replace or wrap embed_chunks to integrate other providers:
  - Keep batch processing for efficiency.
  - Normalize outputs to match existing embedding structure.
  - Maintain metadata propagation.

#### Custom Tool Functions
- Native approach: Define Python functions and pass schemas to the agent loop.
- LangChain approach: Decorate functions with @tool and register with create_agent.
- Error handling: Include robust try/except blocks and clear return messages.

Best practices:
- Validate inputs inside tools.
- Return structured results to simplify LLM post-processing.
- Log errors without exposing sensitive data.

**Section sources**
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [AI_Agent_With _DirectAPI.ipynb:147-200](file://AI_Agent_With _DirectAPI.ipynb#L147-L200)
- [Ai_Agent_with_Langchain.ipynb:114-151](file://Ai_Agent_with_Langchain.ipynb#L114-L151)

### Performance Tuning Parameters
- Chunking:
  - Increase chunk_size for longer coherent passages; decrease for precise retrieval.
  - Adjust chunk_overlap to balance context continuity and redundancy.
- Embeddings:
  - Increase batch_size to reduce API overhead; monitor memory constraints.
  - Prefer normalized embeddings for stable cosine similarity.
- Retrieval:
  - Tune k (top_k) in search/askAI to control context volume.
- Generation:
  - Lower temperature for deterministic answers; raise for creativity.
  - Cap max_tokens to prevent excessive output and cost.
- Local inference:
  - Adjust n_ctx, n_gpu_layers, n_threads for optimal speed/memory trade-offs.

**Section sources**
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:327-369](file://VectorStore_v2.py#L327-L369)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)
- [AI_Agent_With_LocalLLM.ipynb:85-91](file://AI_Agent_With_LocalLLM.ipynb#L85-L91)

### Production Deployment Considerations
- Secrets management:
  - Store OPENROUTER_API_KEY and OPENAI_API_KEY in secure environment variables or secret managers.
  - Never commit .env files; rely on .gitignore.
- Reliability:
  - Implement retries and timeouts for API calls.
  - Validate API keys at startup; fail fast with clear errors.
- Scalability:
  - Use connection pooling for HTTP clients.
  - Cache embeddings where appropriate; avoid recomputation.
- Monitoring:
  - Log latency, token usage, and error rates.
  - Track retrieval quality metrics (similarity scores, hit rate).
- Storage:
  - Persist vector stores incrementally; version indices.
  - Secure access to vector store files and indexes.
- Compliance:
  - Respect provider terms and data residency requirements.
  - Redact sensitive content before logging.

[No sources needed since this section provides general guidance]

## Dependency Analysis
The project’s runtime dependencies include environment management, HTTP clients, OpenAI SDK, numerical libraries, tokenizers, document parsers, LangChain ecosystem, local inference, sentence transformers, and FAISS.

```mermaid
graph LR
A["python-dotenv"] --> B["VectorStore_v2.py"]
C["requests"] --> B
D["openai"] --> B
E["numpy"] --> B
F["tiktoken"] --> B
G["PyPDF2"] --> B
H["python-docx"] --> B
I["openpyxl"] --> B
J["xlrd"] --> B
K["langchain*"] --> L["Ai_Agent_with_Langchain.ipynb"]
M["llama-cpp-python"] --> N["AI_Agent_With_LocalLLM.ipynb"]
O["sentence-transformers"] --> N
P["faiss-cpu"] --> L
Q["pypdf"] --> L
```

**Diagram sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Performance Considerations
- Indexing throughput:
  - Increase batch_size to maximize embedding API utilization.
  - Parallelize document loading cautiously; respect API rate limits.
- Retrieval accuracy:
  - Experiment with chunk_size and chunk_overlap to improve recall.
  - Adjust top_k to balance context richness and noise.
- Latency:
  - Preload local models and embeddings.
  - Use cached vector stores to avoid rebuilds.
- Cost control:
  - Limit max_tokens and temperature to reduce token consumption.
  - Prefer efficient embedding models for large corpora.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Missing API keys:
  - Ensure .env contains the correct variable names and valid keys.
  - Verify that code reads the same variable names used in notebooks.
- Function calling errors:
  - Some free models have limited function calling support; switch models or disable tool use.
- Vector store creation failures:
  - Check document readability and supported formats.
  - Confirm API keys and network connectivity.
- LangChain import errors:
  - Install dependencies from requirements.txt.
  - Re-run install cells in notebooks if necessary.

**Section sources**
- [README.md:438-473](file://README.md#L438-L473)

## Conclusion
This guide outlined how to configure and customize the AI Agent Demo across native, LangChain, and local implementations. By tuning environment variables, model parameters, vector store settings, and embedding providers, you can tailor the system to your data and performance needs. Extension points allow adding custom loaders, embedding backends, and tools. Apply the performance and production recommendations to achieve reliable, scalable deployments.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Appendix A: Configuration Reference Summary
- Environment variables:
  - OPENROUTER_API_KEY: Used by OpenRouter integrations.
  - OPENAI_API_KEY: Used by OpenAI integrations.
- Model parameters:
  - temperature: Controls randomness.
  - max_tokens: Response length limit.
  - model: Provider/model identifier.
- Vector store parameters:
  - chunk_size: Tokens per chunk.
  - chunk_overlap: Overlap between chunks.
  - batch_size: Embedding batch size.
- Embedding providers:
  - OpenAI/OpenRouter: text-embedding-3-small default.
  - Local: bge-micro-v2 or multilingual-e5-small.

**Section sources**
- [VectorStore_v2.py:51-94](file://VectorStore_v2.py#L51-L94)
- [querykb_v2.py:47-91](file://querykb_v2.py#L47-L91)
- [README.md:372-385](file://README.md#L372-L385)