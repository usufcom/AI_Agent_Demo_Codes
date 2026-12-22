# Troubleshooting & FAQ

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [requirements.txt](file://requirements.txt)
- [env.example](file://env.example)
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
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
This document provides comprehensive troubleshooting and frequently asked questions for all three implementation approaches in the project:
- Native API approach (direct HTTP calls to OpenRouter)
- LangChain-based approach (OpenRouter via LangChain abstractions)
- Local LLM approach (GGUF models with local embeddings)

It covers API key problems, authentication errors, network connectivity issues, function calling errors across different models, vector store creation failures, embedding generation problems, LangChain import errors, dependency conflicts, version compatibility, local model loading, GGUF model issues, performance bottlenecks, model selection guidance, cost optimization tips, production deployment considerations, error message interpretations, and step-by-step resolution guides.

## Project Structure
The repository contains three notebooks demonstrating different approaches, plus two Python modules that implement a native RAG pipeline. The README explains prerequisites, installation, usage, supported file formats, configuration, and basic troubleshooting.

```mermaid
graph TB
subgraph "Notebooks"
A["AI_Agent_With _DirectAPI.ipynb"]
B["Ai_Agent_with_Langchain.ipynb"]
C["AI_Agent_With_LocalLLM.ipynb"]
end
subgraph "Native Modules"
D["VectorStore_v2.py"]
E["querykb_v2.py"]
end
subgraph "Config"
F["requirements.txt"]
G["env.example"]
H[".env (not committed)"]
end
A --> D
A --> E
B --> F
C --> F
D --> F
E --> F
A --> H
B --> H
C --> H
```

**Diagram sources**
- [README.md:169-187](file://README.md#L169-L187)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [env.example:1-8](file://env.example#L1-L8)

**Section sources**
- [README.md:1-519](file://README.md#L1-L519)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)
- [env.example:1-8](file://env.example#L1-L8)

## Core Components
- VectorStore_v2.py: Native vector store creation and management without LangChain. Handles document loading from multiple formats, token-based chunking, batched embedding creation (via OpenAI-compatible APIs or local SentenceTransformer), and JSON storage.
- querykb_v2.py: Native RAG query interface using cosine similarity search and context-aware answers. Supports local embedder/LLM or OpenAI/OpenRouter APIs.
- Notebooks:
  - AI_Agent_With _DirectAPI.ipynb: Direct HTTP requests to OpenRouter, manual tool schemas, custom RAG using VectorStore_v2.py and querykb_v2.py.
  - Ai_Agent_with_Langchain.ipynb: LangChain patterns (ChatOpenRouter, LCEL chains, create_agent tools, FAISS index).
  - AI_Agent_With_LocalLLM.ipynb: Local GGUF inference and local embeddings; builds and queries a local vector index.

**Section sources**
- [VectorStore_v2.py:1-433](file://VectorStore_v2.py#L1-L433)
- [querykb_v2.py:1-324](file://querykb_v2.py#L1-L324)
- [AI_Agent_With _DirectAPI.ipynb:1-200](file://AI_Agent_With _DirectAPI.ipynb#L1-L200)
- [Ai_Agent_with_Langchain.ipynb:1-200](file://Ai_Agent_with_Langchain.ipynb#L1-L200)
- [AI_Agent_With_LocalLLM.ipynb:1-200](file://AI_Agent_With_LocalLLM.ipynb#L1-L200)

## Architecture Overview
The system supports three parallel workflows:
- Native API workflow: direct requests to OpenRouter chat completions and embeddings endpoints, with custom tool loops and JSON vector store.
- LangChain workflow: ChatOpenRouter, LCEL chains, @tool decorators, FAISS vector store.
- Local workflow: llama-cpp-python GGUF model + sentence-transformers embeddings, local vector index.

```mermaid
sequenceDiagram
participant User as "User"
participant Notebook as "Notebook Cell"
participant Native as "VectorStore_v2 / querykb_v2"
participant OpenRouter as "OpenRouter API"
participant Local as "Local Embeddings/LLM"
User->>Notebook : Run notebook cell
alt Native API path
Notebook->>Native : extract_save_vector_store(...)
Native->>OpenRouter : embeddings.create(...)
OpenRouter-->>Native : vectors
Native-->>Notebook : JSON vector store
Notebook->>Native : askAI(query, system_prompt)
Native->>OpenRouter : chat.completions(...)
OpenRouter-->>Native : answer
Native-->>Notebook : answer + context
else LangChain path
Notebook->>LangChain : ChatOpenRouter.invoke()
LangChain->>OpenRouter : chat.completions(...)
OpenRouter-->>LangChain : response
LangChain-->>Notebook : parsed output
else Local path
Notebook->>Local : load GGUF + SentenceTransformer
Local-->>Notebook : ready
Notebook->>Local : build index from docs/
Local-->>Notebook : saved index
Notebook->>Local : askAI(query)
Local-->>Notebook : answer + context
end
```

**Diagram sources**
- [VectorStore_v2.py:397-433](file://VectorStore_v2.py#L397-L433)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)
- [Ai_Agent_with_Langchain.ipynb:100-151](file://Ai_Agent_with_Langchain.ipynb#L100-L151)
- [AI_Agent_With_LocalLLM.ipynb:80-116](file://AI_Agent_With_LocalLLM.ipynb#L80-L116)

## Detailed Component Analysis

### Native API Approach (DirectHTTP)
Common issues:
- API key variable mismatch: the notebook reads OPENROUTER_ETIIAC_API_KEY while env.example defines OPENROUTER_API_KEY. Ensure consistent naming or update .env accordingly.
- Function calling errors: some free models have limited support; switch models or handle errors gracefully.
- Network timeouts and rate limits: add retries and backoff when calling OpenRouter endpoints.

Resolution steps:
- Verify environment variables are present and correctly named.
- Test a minimal request to confirm connectivity.
- For function calling, try alternative models listed in the notebook comments.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:47-105](file://AI_Agent_With _DirectAPI.ipynb#L47-L105)
- [AI_Agent_With _DirectAPI.ipynb:147-200](file://AI_Agent_With _DirectAPI.ipynb#L147-L200)
- [README.md:438-473](file://README.md#L438-L473)

### LangChain Approach
Common issues:
- Import errors due to missing packages or incompatible versions.
- Environment variable not found by ChatOpenRouter.
- FAISS index creation failures due to PDF loader or splitter misconfiguration.

Resolution steps:
- Install dependencies from requirements.txt.
- Confirm OPENROUTER_API_KEY is set in .env and accessible via os.getenv.
- Validate PDFs and ensure langchain-community loaders are installed.

**Section sources**
- [Ai_Agent_with_Langchain.ipynb:45-65](file://Ai_Agent_with_Langchain.ipynb#L45-L65)
- [Ai_Agent_with_Langchain.ipynb:100-151](file://Ai_Agent_with_Langchain.ipynb#L100-L151)
- [requirements.txt:30-49](file://requirements.txt#L30-L49)

### Local LLM Approach
Common issues:
- GGUF model loading failures (missing file, incompatible quantization, GPU offload settings).
- Embedding model download/save issues on first run.
- Performance bottlenecks due to CPU-only inference or large context windows.

Resolution steps:
- Place GGUF files under local_llm_models/ and verify paths.
- Allow initial download of embedding model; ensure internet access on first run.
- Tune n_ctx, n_gpu_layers, n_threads for your hardware.

**Section sources**
- [AI_Agent_With_LocalLLM.ipynb:80-116](file://AI_Agent_With_LocalLLM.ipynb#L80-L116)
- [AI_Agent_With_LocalLLM.ipynb:164-192](file://AI_Agent_With_LocalLLM.ipynb#L164-L192)
- [README.md:22-39](file://README.md#L22-L39)

## Dependency Analysis
Key dependencies and their roles:
- python-dotenv: Load API keys from .env.
- requests: HTTP calls to OpenRouter endpoints.
- openai: Client for embeddings and chat completions via OpenAI-compatible base_url.
- numpy: Vector math for cosine similarity.
- tiktoken: Token-based text chunking.
- PyPDF2, python-docx, openpyxl, xlrd: Document parsing for native RAG.
- langchain ecosystem: Chains, prompts, agents, splitters, embeddings, FAISS.
- llama-cpp-python: Local GGUF inference.
- sentence-transformers: Local embeddings.
- faiss-cpu: Vector store for LangChain RAG.
- pypdf: PDF loading for LangChain.

```mermaid
graph LR
A["Python App"] --> B["python-dotenv"]
A --> C["requests"]
A --> D["openai"]
A --> E["numpy"]
A --> F["tiktoken"]
A --> G["PyPDF2/python-docx/openpyxl/xlrd"]
A --> H["langchain*"]
A --> I["llama-cpp-python"]
A --> J["sentence-transformers"]
A --> K["faiss-cpu"]
A --> L["pypdf"]
```

**Diagram sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Performance Considerations
- Batch size: Increase batch_size in VectorStore_v2.py to reduce API overhead during embedding creation.
- Chunk size and overlap: Adjust chunk_size and chunk_overlap to balance retrieval quality and token budget.
- Local model tuning: For GGUF, tune n_ctx, n_gpu_layers, n_threads to match hardware capabilities.
- Embedding normalization: Use normalize_embeddings=True for better cosine similarity results.
- Retrieval k: Lower top_k/k reduces context size and improves latency at the cost of recall.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### API Key Problems
Symptoms:
- ValueError indicating API key not found.
- HTTP 401 Unauthorized responses from OpenRouter.

Root causes:
- Missing .env file or incorrect variable names.
- Using OPENROUTER_ETIIAC_API_KEY in notebooks but env.example defines OPENROUTER_API_KEY.

Resolutions:
- Copy env.example to .env and fill in OPENROUTER_API_KEY.
- Ensure notebooks read the same variable name used in .env.
- Verify the key is valid and has sufficient quota.

**Section sources**
- [env.example:1-8](file://env.example#L1-L8)
- [VectorStore_v2.py:67-87](file://VectorStore_v2.py#L67-L87)
- [querykb_v2.py:66-84](file://querykb_v2.py#L66-L84)
- [AI_Agent_With _DirectAPI.ipynb:47-105](file://AI_Agent_With _DirectAPI.ipynb#L47-L105)
- [Ai_Agent_with_Langchain.ipynb:100-151](file://Ai_Agent_with_Langchain.ipynb#L100-L151)

### Authentication Errors
Symptoms:
- 401/403 status codes from OpenRouter.
- Authorization header missing or malformed.

Root causes:
- Incorrect base_url for OpenRouter.
- Missing Referer/X-OpenRouter-Title headers in raw requests.

Resolutions:
- Use base_url="https://openrouter.ai/api/v1" when constructing OpenAI client for OpenRouter.
- Include Authorization, Content-Type, Referer, X-OpenRouter-Title headers in direct requests.
- Confirm app attribution fields if using ChatOpenRouter.

**Section sources**
- [VectorStore_v2.py:79-87](file://VectorStore_v2.py#L79-L87)
- [querykb_v2.py:129-149](file://querykb_v2.py#L129-L149)
- [querykb_v2.py:293-313](file://querykb_v2.py#L293-L313)
- [Ai_Agent_with_Langchain.ipynb:138-151](file://Ai_Agent_with_Langchain.ipynb#L138-L151)

### Network Connectivity Issues
Symptoms:
- Timeouts or connection errors when calling embeddings/chat endpoints.
- Intermittent failures during batch embedding.

Root causes:
- Firewall/proxy restrictions.
- Rate limiting or quota exhaustion.

Resolutions:
- Add retry logic with exponential backoff around HTTP calls.
- Check quotas and billing on OpenRouter dashboard.
- Reduce batch_size and increase chunk_size to minimize number of API calls.

**Section sources**
- [querykb_v2.py:129-149](file://querykb_v2.py#L129-L149)
- [querykb_v2.py:293-313](file://querykb_v2.py#L293-L313)

### Function Calling Errors Across Models
Symptoms:
- Model returns no function_call field or throws schema validation errors.
- Free models reject function definitions.

Root causes:
- Limited function calling support in certain free models.
- Incompatible tool schema format.

Resolutions:
- Switch to a model known to support function calling (e.g., google/gemini-2.5-flash-lite or openai/gpt-oss-20b:free).
- Validate tool schemas against OpenRouter specification.
- Implement fallback behavior when function calling is unsupported.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:147-200](file://AI_Agent_With _DirectAPI.ipynb#L147-L200)
- [README.md:438-449](file://README.md#L438-L449)

### Vector Store Creation Failures
Symptoms:
- PermissionError when saving JSON vector store.
- Empty or partial vector store after processing docs/.

Root causes:
- Output directory not writable.
- Unsupported or corrupted documents.
- API key or embedding model issues.

Resolutions:
- Ensure write permissions to vectorstore/vector_store.json.
- Validate documents in docs/ and supported formats.
- Verify embedding model availability and API key validity.

**Section sources**
- [VectorStore_v2.py:371-396](file://VectorStore_v2.py#L371-L396)
- [VectorStore_v2.py:253-258](file://VectorStore_v2.py#L253-L258)
- [README.md:452-458](file://README.md#L452-L458)

### Embedding Generation Problems
Symptoms:
- Empty embeddings or shape mismatches.
- Slow embedding creation.

Root causes:
- Non-normalized vectors causing poor similarity.
- Large batch sizes overwhelming memory or API limits.

Resolutions:
- Use normalize_embeddings=True for local embeddings.
- Tune batch_size to fit memory and API constraints.
- Prefer smaller embedding models for speed.

**Section sources**
- [VectorStore_v2.py:327-369](file://VectorStore_v2.py#L327-L369)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)

### LangChain Import Errors
Symptoms:
- ModuleNotFoundError for langchain_openrouter, langchain-core, etc.
- Version incompatibilities between langchain packages.

Root causes:
- Missing or outdated packages.
- Mixed major versions across langchain components.

Resolutions:
- Install from requirements.txt.
- Pin compatible versions per requirements.txt.
- Reinstall langchain-openrouter and related packages.

**Section sources**
- [requirements.txt:30-49](file://requirements.txt#L30-L49)
- [Ai_Agent_with_Langchain.ipynb:45-65](file://Ai_Agent_with_Langchain.ipynb#L45-L65)
- [README.md:460-464](file://README.md#L460-L464)

### Dependency Conflicts and Version Compatibility
Symptoms:
- Conflicting transitive dependencies.
- Runtime errors due to API changes in newer versions.

Root causes:
- Upgrading packages independently.
- Mixing langchain and langchain-* packages with incompatible versions.

Resolutions:
- Use pip install -r requirements.txt to align versions.
- Avoid upgrading individual packages unless necessary.
- Test after upgrades in an isolated environment.

**Section sources**
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

### Local Model Loading and GGUF Issues
Symptoms:
- Model fails to load or crashes on initialization.
- Very slow generation times.

Root causes:
- Wrong model_path or missing GGUF file.
- GPU offloading misconfigured for available hardware.
- Excessive n_ctx leading to memory pressure.

Resolutions:
- Verify GGUF file exists under local_llm_models/.
- Set n_gpu_layers=-1 only if GPU is available; otherwise use CPU threads.
- Reduce n_ctx and n_threads to match hardware.

**Section sources**
- [AI_Agent_With_LocalLLM.ipynb:80-116](file://AI_Agent_With_LocalLLM.ipynb#L80-L116)

### Performance Bottlenecks
Symptoms:
- Long indexing time.
- High latency on askAI.

Root causes:
- Small batch_size increasing API calls.
- Large chunk_size inflating context window.
- High k returning excessive context.

Resolutions:
- Increase batch_size to reduce API overhead.
- Optimize chunk_size/chunk_overlap for domain content.
- Lower k to reduce context size and improve response time.

**Section sources**
- [VectorStore_v2.py:327-369](file://VectorStore_v2.py#L327-L369)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

### Error Message Interpretations and Step-by-Step Resolutions
- "API key for {provider} not found":
  - Ensure .env exists and contains the correct variable name.
  - Confirm notebooks read the same variable name used in .env.
- "Unsupported API provider":
  - Use 'openai' or 'openrouter' consistently.
- "❌ Vectorstore not loaded":
  - Call load_vector_store_local or pass vector_store_path during initialization.
- PermissionError on save:
  - Ensure write permissions to vectorstore directory.

**Section sources**
- [VectorStore_v2.py:76-87](file://VectorStore_v2.py#L76-L87)
- [querykb_v2.py:74-84](file://querykb_v2.py#L74-L84)
- [querykb_v2.py:199-202](file://querykb_v2.py#L199-L202)
- [querykb_v2.py:252-255](file://querykb_v2.py#L252-L255)
- [VectorStore_v2.py:394-396](file://VectorStore_v2.py#L394-L396)

### Frequently Asked Questions

#### Which notebook should I start with?
- Start with the native API notebook to understand fundamentals, then move to LangChain for higher-level abstractions.

**Section sources**
- [README.md:115-131](file://README.md#L115-L131)

#### How do I choose a model?
- For function calling, prefer models with strong tool support (e.g., google/gemini-2.5-flash-lite).
- For cost-sensitive tasks, use free models where possible and monitor quotas.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:60-71](file://AI_Agent_With _DirectAPI.ipynb#L60-L71)
- [Ai_Agent_with_Langchain.ipynb:129-136](file://Ai_Agent_with_Langchain.ipynb#L129-L136)

#### How can I optimize costs?
- Use smaller embedding models and tune batch_size.
- Reduce max_tokens and temperature for deterministic outputs.
- Cache vector stores and reuse them across runs.

**Section sources**
- [VectorStore_v2.py:327-369](file://VectorStore_v2.py#L327-L369)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

#### What are production deployment considerations?
- Centralize API keys in secure secret management.
- Add retries, timeouts, and circuit breakers for external APIs.
- Monitor quotas and costs; implement logging and alerting.
- Containerize environments and pin dependency versions.

[No sources needed since this section provides general guidance]

## Conclusion
This guide consolidates common issues and resolutions across the native API, LangChain, and local LLM approaches. By validating environment variables, ensuring compatible dependencies, tuning model and embedding parameters, and applying robust error handling and performance optimizations, you can reliably build and operate RAG systems and agentic workflows in both development and production contexts.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Quick Checklist
- Create .env with correct API key variable names.
- Install dependencies from requirements.txt.
- Validate documents in docs/ and supported formats.
- Test a minimal API call before building vector stores.
- Tune batch_size, chunk_size, chunk_overlap, and k.
- For local models, verify GGUF paths and hardware settings.

**Section sources**
- [README.md:193-218](file://README.md#L193-L218)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)