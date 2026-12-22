# Built-in RAG Pipeline with FAISS

<cite>
**Referenced Files in This Document**
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
- [AI_Agent_with_Langchain.ipynb](file://AI_Agent_with_Langchain.ipynb)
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
This document explains LangChain’s built-in RAG pipeline using the FAISS vector store as implemented in this repository, and compares it to the native VectorStore_v2.py implementation. It covers document loading, text splitting, embedding creation, vector index management through LangChain abstractions, the retriever pattern, similarity search configuration, and context assembly for responses. It also shows how to process PDFs, Word documents, and other file formats via LangChain loaders, and how to configure chunk sizes, overlap settings, and similarity thresholds. Finally, it highlights the benefits of abstraction provided by LangChain over a custom native approach.

## Project Structure
The project demonstrates two parallel RAG implementations:
- Native approach: VectorStore_v2.py (document processing, token-based chunking, embeddings, JSON storage) and querykb_v2.py (cosine similarity search and QA).
- LangChain approach: AI_Agent_with_Langchain.ipynb (LangChain document loaders, RecursiveCharacterTextSplitter, OpenRouter embeddings, FAISS vector store, LCEL RAG chain).

```mermaid
graph TB
subgraph "Native Implementation"
VSV["VectorStore_v2.py<br/>Document loading, chunking, embeddings, JSON"]
QKB["querykb_v2.py<br/>Cosine similarity search + QA"]
JSTORE["vectorstore/vector_store.json"]
end
subgraph "LangChain Implementation"
LCNOTE["AI_Agent_with_Langchain.ipynb<br/>Loaders, splitter, embeddings, FAISS, LCEL"]
FAISSIDX["vectorstore/langchain_faiss/<br/>FAISS index"]
end
DOCS["docs/ (PDF, DOCX, TXT)"] --> VSV
DOCS --> LCNOTE
VSV --> JSTORE
QKB --> JSTORE
LCNOTE --> FAISSIDX
```

**Diagram sources**
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [AI_Agent_with_Langchain.ipynb:580-642](file://AI_Agent_with_Langchain.ipynb#L580-L642)

**Section sources**
- [README.md:169-187](file://README.md#L169-L187)
- [README.md:349-363](file://README.md#L349-L363)

## Core Components
- Native Vector Store: A self-contained class that loads multiple document formats, performs token-based chunking, creates embeddings via OpenAI-compatible APIs or local embedders, and persists results to JSON.
- Native Query Interface: Loads the JSON vector store, computes cosine similarity between query embeddings and stored vectors, and generates answers by assembling context from top-k chunks.
- LangChain RAG Pipeline: Uses LangChain community loaders for PDF/DOCX/TXT, RecursiveCharacterTextSplitter for chunking, OpenRouter-backed embeddings, and FAISS for fast similarity search. The retriever pattern is used to fetch top-k chunks, which are formatted into context and passed to an LLM via an LCEL chain.

Key responsibilities:
- Document loading: Multiple formats supported natively; LangChain provides standardized loaders.
- Text splitting: Token-based vs character-based splitters with configurable size and overlap.
- Embeddings: API-based or local models; consistent across both approaches.
- Indexing: JSON list vs FAISS index with persistence.
- Retrieval: Cosine similarity vs FAISS similarity search with k parameter.
- Context assembly: Manual prompt construction vs LCEL prompt template.

**Section sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-369](file://VectorStore_v2.py#L260-L369)
- [querykb_v2.py:31-90](file://querykb_v2.py#L31-L90)
- [querykb_v2.py:114-174](file://querykb_v2.py#L114-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)
- [AI_Agent_with_Langchain.ipynb:580-642](file://AI_Agent_with_Langchain.ipynb#L580-L642)
- [AI_Agent_with_Langchain.ipynb:682-712](file://AI_Agent_with_Langchain.ipynb#L682-L712)

## Architecture Overview
Two RAG architectures coexist in this repository:

- Native RAG: Documents are loaded, chunked, embedded, and saved to a JSON vector store. Queries are embedded and compared against all stored vectors using cosine similarity. Top-k chunks are assembled into a system prompt and sent to the chat model.
- LangChain RAG: Documents are loaded via LangChain loaders, split with RecursiveCharacterTextSplitter, embedded via OpenRouter embeddings, and indexed into FAISS. A retriever returns top-k chunks, which are formatted into a prompt and passed to the LLM via an LCEL chain.

```mermaid
sequenceDiagram
participant User as "User"
participant LCNotebook as "LangChain Notebook"
participant Loader as "LangChain Loaders"
participant Splitter as "RecursiveCharacterTextSplitter"
participant Embedder as "OpenRouterEmbeddings"
participant FAISS as "FAISS Vector Store"
participant Retriever as "Retriever"
participant Prompt as "ChatPromptTemplate"
participant LLM as "ChatOpenRouter"
User->>LCNotebook : Build index / Ask question
LCNotebook->>Loader : Load PDF/DOCX/TXT
Loader-->>LCNotebook : Documents
LCNotebook->>Splitter : Split documents
Splitter-->>LCNotebook : Chunks
LCNotebook->>Embedder : Create embeddings
Embedder-->>LCNotebook : Embeddings
LCNotebook->>FAISS : from_documents() + save_local()
Note over FAISS : Persisted at vectorstore/langchain_faiss/
User->>Retriever : Invoke(question)
Retriever->>FAISS : Similarity search(k=5)
FAISS-->>Retriever : Top-k chunks
Retriever-->>Prompt : format_docs(chunks)
Prompt-->>LLM : System prompt + Question
LLM-->>User : Answer grounded in context
```

**Diagram sources**
- [AI_Agent_with_Langchain.ipynb:580-642](file://AI_Agent_with_Langchain.ipynb#L580-L642)
- [AI_Agent_with_Langchain.ipynb:682-712](file://AI_Agent_with_Langchain.ipynb#L682-L712)

## Detailed Component Analysis

### Native Vector Store (VectorStore_v2.py)
Responsibilities:
- Initialize with API provider and optional local embedder.
- Load documents from a folder supporting PDF, DOCX, XLS/XLSX, TXT, JSON.
- Chunk text using tiktoken with configurable chunk_size and chunk_overlap.
- Create embeddings in batches via OpenAI-compatible API or local SentenceTransformer-like embedder.
- Save embeddings to a JSON file.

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
```

**Diagram sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-369](file://VectorStore_v2.py#L260-L369)
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)

Key behaviors:
- Document loading preserves metadata such as source filename, page numbers, sheet names, and content type.
- Token-based chunking uses cl100k_base encoding to align with GPT-family models.
- Embedding supports both remote API and local embedder paths, including special handling for multilingual E5 models.
- Persistence writes UTF-8 JSON with human-readable formatting.

**Section sources**
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-369](file://VectorStore_v2.py#L260-L369)
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)

### Native Query Interface (querykb_v2.py)
Responsibilities:
- Load JSON vector store.
- Create embeddings for queries via API or local embedder.
- Compute cosine similarity across all stored vectors.
- Return top-k most similar chunks.
- Assemble context and generate answers via OpenRouter or OpenAI chat completions.

```mermaid
flowchart TD
Start(["askAI(query, system_prompt, k)"]) --> CheckStore{"Vector store loaded?"}
CheckStore --> |No| RaiseErr["Raise ValueError"]
CheckStore --> |Yes| Search["search(query, top_k=k)"]
Search --> EmbedQ["_create_embedding(query)"]
EmbedQ --> SimLoop["For each item:<br/>cosine_similarity(q_emb, item.embedding)"]
SimLoop --> Sort["Sort similarities descending"]
Sort --> TopK["Return top-k (score, text, metadata)"]
TopK --> Assemble["Assemble context from retrieved chunks"]
Assemble --> BuildPrompt["Build messages with system prompt + context"]
BuildPrompt --> Gen["Generate answer via local_llm or API"]
Gen --> End(["Return answer, context"])
```

**Diagram sources**
- [querykb_v2.py:114-174](file://querykb_v2.py#L114-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

Configuration:
- top_k controls number of retrieved chunks.
- Similarity metric is cosine similarity.
- Chat parameters include temperature and max_tokens.

**Section sources**
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-174](file://querykb_v2.py#L114-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)

### LangChain RAG Pipeline (AI_Agent_with_Langchain.ipynb)
Responsibilities:
- Load PDFs, DOCX, and TXT files using LangChain community loaders.
- Split documents using RecursiveCharacterTextSplitter with configurable chunk_size and chunk_overlap.
- Create embeddings via OpenRouter-compatible embeddings.
- Build and persist a FAISS index.
- Use a retriever to fetch top-k chunks and assemble context via an LCEL chain.

```mermaid
sequenceDiagram
participant NB as "Notebook Cell"
participant Loader as "PyPDFLoader/UnstructuredWordDocumentLoader/TextLoader"
participant Splitter as "RecursiveCharacterTextSplitter"
participant Embed as "OpenRouterEmbeddings"
participant VS as "FAISS.from_documents()"
participant Ret as "as_retriever(search_kwargs={'k' : 5})"
participant Chain as "LCEL RAG Chain"
NB->>Loader : load()
Loader-->>NB : Documents
NB->>Splitter : split_documents()
Splitter-->>NB : Chunks
NB->>Embed : create embeddings
Embed-->>NB : Embeddings
NB->>VS : from_documents(chunks, embeddings)
VS-->>NB : FAISS index
NB->>Ret : invoke(question)
Ret-->>NB : Top-k chunks
NB->>Chain : invoke(question)
Chain-->>NB : Answer
```

**Diagram sources**
- [AI_Agent_with_Langchain.ipynb:580-642](file://AI_Agent_with_Langchain.ipynb#L580-L642)
- [AI_Agent_with_Langchain.ipynb:682-712](file://AI_Agent_with_Langchain.ipynb#L682-L712)

Key details:
- Supported patterns: *.pdf, *.docx, *.txt.
- Chunking: chunk_size=500, chunk_overlap=50.
- Embeddings: openai/text-embedding-3-small via OpenRouter base URL.
- Index: persisted under vectorstore/langchain_faiss/.
- Retriever: k=5.
- Prompt: instructs LLM to answer only from context.

**Section sources**
- [AI_Agent_with_Langchain.ipynb:580-642](file://AI_Agent_with_Langchain.ipynb#L580-L642)
- [AI_Agent_with_Langchain.ipynb:682-712](file://AI_Agent_with_Langchain.ipynb#L682-L712)

### Document Loading and Formats
- Native implementation supports PDF, DOCX, XLS/XLSX, TXT, JSON with rich metadata preservation.
- LangChain notebook supports PDF, DOCX, TXT via dedicated loaders.

Comparison:
- Native: broader format support out-of-the-box within the module.
- LangChain: leverages community loaders for standardization and easier extension.

**Section sources**
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [AI_Agent_with_Langchain.ipynb:580-642](file://AI_Agent_with_Langchain.ipynb#L580-L642)
- [README.md:349-363](file://README.md#L349-L363)

### Text Splitting and Chunk Configuration
- Native: token-based splitting using tiktoken with chunk_size and chunk_overlap.
- LangChain: RecursiveCharacterTextSplitter with chunk_size and chunk_overlap.

Defaults and examples:
- Native defaults: chunk_size=1000, chunk_overlap=200.
- Notebook example: chunk_size=500, chunk_overlap=50.

Impact:
- Smaller chunks improve retrieval precision but may reduce context continuity.
- Overlap helps maintain semantic coherence across chunk boundaries.

**Section sources**
- [VectorStore_v2.py:51-64](file://VectorStore_v2.py#L51-L64)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [AI_Agent_with_Langchain.ipynb:592-594](file://AI_Agent_with_Langchain.ipynb#L592-L594)
- [AI_Agent_with_Langchain.ipynb:631-636](file://AI_Agent_with_Langchain.ipynb#L631-L636)
- [README.md:372-377](file://README.md#L372-L377)

### Embedding Creation
- Native: batched API calls or local embedder; supports multilingual E5 prefix handling.
- LangChain: OpenRouterEmbeddings configured with OpenRouter base URL and API key.

Considerations:
- Batch size reduces API overhead in native implementation.
- Local embedder enables fully offline pipelines when available.

**Section sources**
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [AI_Agent_with_Langchain.ipynb:595-601](file://AI_Agent_with_Langchain.ipynb#L595-L601)

### Vector Index Management
- Native: JSON list of embeddings with text and metadata; manual loading and cosine similarity computation.
- LangChain: FAISS index created via FAISS.from_documents and persisted with save_local; reloaded via load_local.

Benefits:
- FAISS provides optimized similarity search and easy persistence.
- JSON approach offers transparency and portability without external dependencies.

**Section sources**
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [AI_Agent_with_Langchain.ipynb:638-642](file://AI_Agent_with_Langchain.ipynb#L638-L642)
- [AI_Agent_with_Langchain.ipynb:652-654](file://AI_Agent_with_Langchain.ipynb#L652-L654)

### Retriever Pattern and Similarity Search
- Native: explicit search method computing cosine similarity across all vectors and returning top-k.
- LangChain: retriever = vectorstore.as_retriever(search_kwargs={"k": 5}); similarity search handled by FAISS.

Thresholds:
- Native: similarity scores can be filtered post-retrieval if needed.
- LangChain: FAISS similarity threshold can be set via search_kwargs (e.g., score_threshold), though not shown in the notebook; k is configured.

**Section sources**
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [AI_Agent_with_Langchain.ipynb:686-688](file://AI_Agent_with_Langchain.ipynb#L686-L688)

### Context Assembly for Responses
- Native: manually constructs system prompt with retrieved chunks and metadata annotations.
- LangChain: ChatPromptTemplate defines instructions; format_docs joins chunk contents; LCEL chain wires retriever, prompt, LLM, and output parser.

Quality tips:
- Clear system prompts reduce hallucinations.
- Limiting context to relevant chunks improves answer grounding.

**Section sources**
- [querykb_v2.py:226-323](file://querykb_v2.py#L226-L323)
- [AI_Agent_with_Langchain.ipynb:682-712](file://AI_Agent_with_Langchain.ipynb#L682-L712)

## Dependency Analysis
High-level dependencies:
- Native: Python standard library, dotenv, numpy, tiktoken, openai, PyPDF2, python-docx, openpyxl, xlrd, requests.
- LangChain: langchain_community, langchain_text_splitters, langchain_openai, FAISS, plus OpenRouter integration via OpenAI-compatible endpoint.

```mermaid
graph LR
subgraph "Native"
VSV["VectorStore_v2.py"]
QKB["querykb_v2.py"]
DepN["dotenv, numpy, tiktoken, openai,<br/>PyPDF2, python-docx, openpyxl, xlrd, requests"]
end
subgraph "LangChain"
LCN["AI_Agent_with_Langchain.ipynb"]
DepL["langchain_community,<br/>langchain_text_splitters,<br/>langchain_openai, FAISS"]
end
VSV --> DepN
QKB --> DepN
LCN --> DepL
```

**Diagram sources**
- [VectorStore_v2.py:23-33](file://VectorStore_v2.py#L23-L33)
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)
- [AI_Agent_with_Langchain.ipynb:582-587](file://AI_Agent_with_Langchain.ipynb#L582-L587)

**Section sources**
- [VectorStore_v2.py:23-33](file://VectorStore_v2.py#L23-L33)
- [querykb_v2.py:22-28](file://querykb_v2.py#L22-L28)
- [AI_Agent_with_Langchain.ipynb:582-587](file://AI_Agent_with_Langchain.ipynb#L582-L587)

## Performance Considerations
- Chunk size and overlap: Smaller chunks increase retrieval precision but require more indexing and potentially more tokens in prompts. Larger chunks risk losing granularity.
- Batch size: Native implementation batches embeddings to reduce API overhead; tune based on throughput and memory constraints.
- Similarity search: FAISS is optimized for fast ANN search; native cosine similarity iterates over all vectors, which scales linearly with corpus size.
- Prompt length: Excessive context can exceed model limits; adjust k and chunk size to fit within token budgets.
- Embedding model choice: Smaller models reduce cost and latency; ensure dimensionality matches downstream index requirements.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Missing API keys: Ensure OPENROUTER_API_KEY (and OPENAI_API_KEY if applicable) are present in .env and correctly named.
- Unsupported file formats: Native supports PDF, DOCX, XLS/XLSX, TXT, JSON; LangChain notebook supports PDF, DOCX, TXT. Add files accordingly.
- Import errors: Install dependencies via requirements.txt; LangChain notebook includes install steps.
- Vector store not loaded: For native RAG, ensure vector_store_path points to a valid JSON file before querying.
- Function calling limitations: Some free models have limited function-calling support; switch models if necessary.

**Section sources**
- [README.md:438-472](file://README.md#L438-L472)
- [querykb_v2.py:200-201](file://querykb_v2.py#L200-L201)
- [VectorStore_v2.py:76-87](file://VectorStore_v2.py#L76-L87)

## Conclusion
This repository demonstrates two complementary RAG approaches:
- A native implementation that provides full control over document processing, chunking, embeddings, and storage, suitable for learning internals and minimizing dependencies.
- A LangChain-based implementation that abstracts these steps with community loaders, splitters, embeddings, and FAISS, enabling rapid prototyping and production-ready pipelines.

LangChain’s abstractions simplify the workflow, provide standardized interfaces, and integrate seamlessly with FAISS for efficient similarity search. The native approach remains valuable for understanding underlying mechanics and for environments where minimal dependencies are preferred.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Configuration Summary
- Chunk size: Native default 1000; notebook example 500.
- Chunk overlap: Native default 200; notebook example 50.
- Batch size: Native only (default 16).
- Similarity threshold: Native allows post-filtering; LangChain FAISS supports threshold via search_kwargs (not shown in notebook).
- Retrieval count: Native search top_k; LangChain retriever k=5.

**Section sources**
- [VectorStore_v2.py:51-64](file://VectorStore_v2.py#L51-L64)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [AI_Agent_with_Langchain.ipynb:592-594](file://AI_Agent_with_Langchain.ipynb#L592-L594)
- [AI_Agent_with_Langchain.ipynb:686-688](file://AI_Agent_with_Langchain.ipynb#L686-L688)
- [README.md:372-377](file://README.md#L372-L377)