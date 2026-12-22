# Getting Started

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [requirements.txt](file://requirements.txt)
- [env.example](file://env.example)
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
- [AI_Agent_With_LocalLLM.ipynb](file://AI_Agent_With_LocalLLM.ipynb)
- [VectorStore_v2.py](file://VectorStore_v2.py)
- [querykb_v2.py](file://querykb_v2.py)
</cite>

## Table of Contents
1. [Introduction](#introduction)
2. [Project Structure](#project-structure)
3. [Prerequisites and Installation](#prerequisites-and-installation)
4. [Environment Variables and API Keys](#environment-variables-and-api-keys)
5. [Jupyter Notebook Setup](#jupyter-notebook-setup)
6. [Quick Start: Three Main Notebooks](#quick-start-three-main-notebooks)
7. [Architecture Overview](#architecture-overview)
8. [Detailed Component Analysis](#detailed-component-analysis)
9. [Troubleshooting Guide](#troubleshooting-guide)
10. [Conclusion](#conclusion)

## Introduction

The AI Agent Demo project demonstrates Agentic AI and Retrieval-Augmented Generation (RAG) through three Jupyter notebooks and supporting Python modules. It shows how to interact with large language models, use tools for function calling, and build a knowledge base from your own documents.

You can run the demos using hosted models via OpenRouter, or run everything locally without an API key. The project includes:

- A native API demo that uses direct HTTP requests and custom RAG classes
- A LangChain tutorial notebook that uses the same concepts with LangChain abstractions
- A local LLM notebook that runs GGUF models and local embeddings on your machine

This guide helps you install dependencies, configure API keys, set up Jupyter, and run each notebook with clear explanations of when to use each approach.

## Project Structure

The repository contains three main notebooks, two core Python modules for RAG, and configuration files for dependencies and environment variables.

```mermaid
graph TB
Root["AI_Agent_Demo_Codes"]
NB1["AI_Agent_With _DirectAPI.ipynb"]
NB2["AI_Agent_With_LocalLLM.ipynb"]
NB3["Ai_Agent_with_Langchain.ipynb"]
VS["VectorStore_v2.py"]
QKB["querykb_v2.py"]
REQ["requirements.txt"]
ENV["env.example"]
DOCS["docs/"]
VSTORE["vectorstore/"]
LOCAL["local_llm_models/"]
Root --> NB1
Root --> NB2
Root --> NB3
Root --> VS
Root --> QKB
Root --> REQ
Root --> ENV
Root --> DOCS
Root --> VSTORE
Root --> LOCAL
NB1 --> VS
NB1 --> QKB
NB2 --> VS
NB2 --> QKB
```

**Diagram sources**
- [README.md:169-187](file://README.md#L169-L187)

Key directories and files:

- `docs/` — Place PDFs, Word files, Excel sheets, text files, and JSON files here for RAG indexing
- `vectorstore/` — Stores generated vector indexes such as `vector_store.json` and `local_vector_store.json`
- `local_llm_models/` — Holds downloaded GGUF chat models and sentence-transformer embedding models
- `requirements.txt` — Lists all Python packages needed by the notebooks and modules
- `env.example` — Template for environment variables containing API keys

**Section sources**
- [README.md:169-187](file://README.md#L169-L187)

## Prerequisites and Installation

### Python Requirements

The project requires Python 3.7 or higher. The notebooks were developed with Python 3.12.3, but any modern Python version should work.

Install the project dependencies with pip:

```bash
pip install -r requirements.txt
```

The dependency file includes:

- Environment variable management with `python-dotenv`
- HTTP requests for OpenRouter API calls
- OpenAI client for embeddings and chat completions
- NumPy for numerical operations
- Tiktoken for token counting and text chunking
- PDF, Word, and Excel processing libraries
- LangChain ecosystem packages for the LangChain notebook
- Local GGUF inference support with `llama-cpp-python`
- Sentence transformers for local embeddings
- FAISS for the LangChain vector store
- PyPDF for LangChain document loading

**Section sources**
- [README.md:193-203](file://README.md#L193-L203)
- [requirements.txt:1-49](file://requirements.txt#L1-L49)

## Environment Variables and API Keys

### Copy the Environment Template

Copy the example environment file to `.env` in the project root:

```bash
cp env.example .env
```

Then edit `.env` and replace the placeholder value with your actual OpenRouter API key.

### OpenRouter API Key

OpenRouter is required for the hosted model notebooks. You must create an account at OpenRouter.ai and obtain an API key from the dashboard.

The code reads the key from the environment variable named `OPENROUTER_API_KEY`. Some notebook cells also reference a different variable name, so verify which variable your environment actually sets. If your code expects `OPENROUTER_ETIIAC_API_KEY`, update either the code or the `.env` file to match.

### Optional OpenAI API Key

An OpenAI API key is optional. It is only needed if you choose to call OpenAI directly instead of routing through OpenRouter for embeddings or chat completions.

If you plan to use the OpenAI provider path, set `OPENAI_API_KEY` in your `.env` file.

### Security Reminder

Never commit your `.env` file to version control. The repository already ignores `.env` in `.gitignore`.

**Section sources**
- [env.example:1-8](file://env.example#L1-L8)
- [README.md:207-219](file://README.md#L207-L219)
- [VectorStore_v2.py:67-87](file://VectorStore_v2.py#L67-L87)
- [querykb_v2.py:66-83](file://querykb_v2.py#L66-L83)

## Jupyter Notebook Setup

Start Jupyter Notebook from the project directory:

```bash
jupyter notebook
```

Open one of the notebooks from the browser interface:

- `AI_Agent_With _DirectAPI.ipynb` — Native API approach
- `AI_Agent_With_LocalLLM.ipynb` — Local GGUF model approach
- `Ai_Agent_with_Langchain.ipynb` — LangChain approach

Run notebook cells sequentially from top to bottom. Each notebook explains its parts in markdown cells before the code cells.

For the local LLM notebook, make sure you are running it from the project root so relative paths like `local_llm_models/` and `docs/` resolve correctly.

**Section sources**
- [README.md:223-238](file://README.md#L223-L238)

## Quick Start: Three Main Notebooks

### Choose the Right Notebook

| Notebook | Approach | Best For |
| --- | --- | --- |
| `AI_Agent_With _DirectAPI.ipynb` | Direct OpenRouter API calls and custom RAG classes | Learning HTTP and API fundamentals with minimal abstractions |
| `AI_Agent_With_LocalLLM.ipynb` | Local GGUF inference and local embedding RAG | Running chat and document Q&A locally without an API key |
| `Ai_Agent_with_Langchain.ipynb` | LangChain framework with ChatOpenRouter, LCEL, agents, and FAISS | Learning LangChain patterns and building on its ecosystem |

Start with the native API notebook to understand how APIs and RAG work under the hood. Then move to the LangChain notebook to see how LangChain simplifies the same patterns. Use the local LLM notebook when you want to avoid hosted API costs or need offline execution.

### Quick Start: Native API Notebook

The native notebook has three parts:

1. **Basic AI Agent** — Sends HTTP requests to the OpenRouter chat completions endpoint using `requests`. It structures conversations with system and user messages and demonstrates model selection, temperature, and token limits.
2. **Function Calling** — Defines tools manually as OpenRouter-compatible JSON schemas and implements a two-step tool loop where the LLM decides whether to call a function, then the Python function runs, and finally the LLM responds.
3. **RAG System** — Uses `VectorStore_v2.py` to process documents and build a JSON vector store, and `querykb_v2.py` for cosine similarity search and context-aware answers.

To run Part 3:

1. Place documents in `docs/`.
2. Create the vector store by running the initialization cell.
3. Query the knowledge base with a question.

The default embedding model is `openai/text-embedding-3-small` via OpenRouter, and the default chat model is `google/gemini-2.5-flash`.

**Section sources**
- [README.md:42-75](file://README.md#L42-L75)
- [README.md:241-306](file://README.md#L241-L306)
- [AI_Agent_With _DirectAPI.ipynb:42-105](file://AI_Agent_With _DirectAPI.ipynb#L42-L105)
- [AI_Agent_With _DirectAPI.ipynb:141-429](file://AI_Agent_With _DirectAPI.ipynb#L141-L429)
- [AI_Agent_With _DirectAPI.ipynb:529-668](file://AI_Agent_With _DirectAPI.ipynb#L529-L668)

### Quick Start: Local LLM Notebook

The local notebook runs entirely on your machine after setup. It does not require an API key.

Steps:

1. Install dependencies with `pip install -r requirements.txt`.
2. Place a GGUF chat model in `local_llm_models/`.
3. Select the model path in Part 2 of the notebook.
4. Uncomment one embedding model option and its matching local folder in Part 3. The first run downloads the embedding model from Hugging Face, so an internet connection is needed initially.
5. Put documents to search in `docs/`.
6. Run the notebook cells from top to bottom.
7. In Part 4, build or refresh the vector index. Run it again after changing documents or the embedding model.
8. In Part 5, ask a question using the saved index.

After both models have been downloaded and saved locally, indexing, retrieval, and answer generation run on your local machine.

**Section sources**
- [README.md:22-40](file://README.md#L22-L40)
- [AI_Agent_With_LocalLLM.ipynb:53-116](file://AI_Agent_With_LocalLLM.ipynb#L53-L116)
- [AI_Agent_With_LocalLLM.ipynb:119-193](file://AI_Agent_With_LocalLLM.ipynb#L119-L193)
- [AI_Agent_With_LocalLLM.ipynb:196-238](file://AI_Agent_With_LocalLLM.ipynb#L196-L238)
- [AI_Agent_With_LocalLLM.ipynb:241-320](file://AI_Agent_With_LocalLLM.ipynb#L241-L320)

### Quick Start: LangChain Notebook

The LangChain notebook mirrors the same three-part structure using LangChain abstractions.

1. **LangChain Basics** — Uses `ChatOpenRouter` from `langchain-openrouter`, reads `OPENROUTER_API_KEY` from `.env`, runs a simple prompt with `llm.invoke()`, and builds a reusable prompt template and LCEL chain.
2. **LangChain Agent with Tools** — Wraps tools with the `@tool` decorator, uses `create_agent()` to handle the full tool-calling loop, and includes the same demo queries as the native notebook plus an interactive cell.
3. **LangChain RAG** — Loads PDFs from `docs/` with `PyPDFLoader`, splits text with `RecursiveCharacterTextSplitter`, creates embeddings via OpenRouter using `OpenAIEmbeddings`, stores vectors in a FAISS index at `vectorstore/langchain_faiss/`, and answers questions with an LCEL RAG chain.

Build the FAISS index from PDFs in `docs/`, then query with the RAG LCEL chain. The index is saved to `vectorstore/langchain_faiss/` and can be reloaded on subsequent runs.

**Section sources**
- [README.md:79-110](file://README.md#L79-L110)
- [README.md:309-345](file://README.md#L309-L345)

## Architecture Overview

The project supports two major RAG architectures: a native implementation and a LangChain-based implementation. Both share the same conceptual flow but differ in libraries and storage formats.

```mermaid
flowchart TD
User["User Question"] --> Embed["Create Embedding"]
Embed --> Search["Similarity Search"]
Search --> Context["Assemble Retrieved Context"]
Context --> Generate["Generate Answer"]
Generate --> Response["Final Response"]
subgraph "Native Implementation"
VS["VectorStore_v2.py"]
QKB["querykb_v2.py"]
JSON["JSON Vector Store"]
end
subgraph "LangChain Implementation"
LC["LangChain Loaders"]
FAISS["FAISS Index"]
LCEL["LCEL Chain"]
end
Embed --> VS
VS --> JSON
JSON --> QKB
QKB --> Generate
Embed --> LC
LC --> FAISS
FAISS --> LCEL
LCEL --> Generate
```

**Diagram sources**
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [README.md:115-131](file://README.md#L115-L131)

## Detailed Component Analysis

### VectorStore_v2.py

`VectorStore_v2.py` provides a native vector store implementation without LangChain. It handles document loading, token-based chunking, embedding creation, and JSON storage.

The `VectorStore` class supports:

- Multiple input formats: PDF, DOCX, Excel, TXT, and JSON
- Token-based text chunking using tiktoken
- Batch processing for efficient embedding creation
- JSON-based vector store storage
- Metadata preservation for source tracking
- Direct OpenAI API integration
- Optional local embedding via a SentenceTransformer-compatible embedder

The constructor accepts an API provider, API key, embedding model, chunk size, chunk overlap, batch size, and an optional local embedder. When a local embedder is provided, no embedding API client or API key is required.

Document loading processes files in sorted order and skips directories. Each document type extracts text while preserving metadata such as source filename, page numbers, sheet names, and content type.

Chunking uses tiktoken with the `cl100k_base` encoding, which is compatible with GPT models. Overlapping chunks help preserve context across boundaries.

Embedding supports both remote providers and local models. For multilingual E5 models, the code prefixes passage text with `passage:` during embedding creation.

**Section sources**
- [VectorStore_v2.py:1-21](file://VectorStore_v2.py#L1-L21)
- [VectorStore_v2.py:36-94](file://VectorStore_v2.py#L36-L94)
- [VectorStore_v2.py:95-258](file://VectorStore_v2.py#L95-L258)
- [VectorStore_v2.py:260-306](file://VectorStore_v2.py#L260-L306)
- [VectorStore_v2.py:308-369](file://VectorStore_v2.py#L308-L369)
- [VectorStore_v2.py:371-433](file://VectorStore_v2.py#L371-L433)

### querykb_v2.py

`querykb_v2.py` provides the query interface for the native vector store. It implements cosine similarity search and question answering using local embedding or LLM models, or OpenAI-compatible APIs.

The `RAG` class supports:

- Loading stored embeddings and metadata from JSON files
- Cosine similarity search for document retrieval
- OpenAI integration for embeddings and response generation
- Context-aware question answering
- Comprehensive error handling and logging

The constructor accepts a vector store path, API provider, API key, embedding model, chat model, local embedder, and local LLM. When both local embedder and local LLM are provided, API credentials are not required.

The `search` method creates an embedding for the query, computes cosine similarity with all stored embeddings, and returns the top-k most similar documents.

The `askAI` method implements the complete RAG pipeline: retrieve relevant chunks, combine them into context, and send the context and query to the configured model for response generation.

Progress callbacks allow notebooks to display query stages such as searching the vector store, embedding the question, comparing embeddings, assembling context, and generating the answer.

**Section sources**
- [querykb_v2.py:1-20](file://querykb_v2.py#L1-L20)
- [querykb_v2.py:31-91](file://querykb_v2.py#L31-L91)
- [querykb_v2.py:92-112](file://querykb_v2.py#L92-L112)
- [querykb_v2.py:114-149](file://querykb_v2.py#L114-L149)
- [querykb_v2.py:151-174](file://querykb_v2.py#L151-L174)
- [querykb_v2.py:176-224](file://querykb_v2.py#L176-L224)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

### Native API Call Flow

The native notebook demonstrates direct API interaction with OpenRouter. The basic agent sends a POST request to the chat completions endpoint with headers, model selection, messages, temperature, and token limits.

```mermaid
sequenceDiagram
participant Notebook as "Notebook Cell"
participant Requests as "HTTP Client"
participant OpenRouter as "OpenRouter API"
participant Model as "LLM Model"
Notebook->>Requests : POST chat completions
Requests->>OpenRouter : Authorization header + JSON payload
OpenRouter->>Model : Forward request
Model-->>OpenRouter : Generated message
OpenRouter-->>Requests : JSON response
Requests-->>Notebook : Parsed result
Notebook->>Notebook : Display formatted response
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:42-105](file://AI_Agent_With _DirectAPI.ipynb#L42-L105)

### Function Calling Flow

Function calling follows a two-step loop. First, the LLM decides whether to call a function. If it does, the Python code executes the function and appends the result to the conversation. Second, the LLM generates a final response using the function results.

```mermaid
flowchart TD
Start(["User Message"]) --> FirstCall["First API Call"]
FirstCall --> HasTools{"Has Tool Calls?"}
HasTools --> |No| ReturnDirect["Return Direct Response"]
HasTools --> |Yes| Execute["Execute Python Functions"]
Execute --> AppendResult["Append Function Results"]
AppendResult --> SecondCall["Second API Call"]
SecondCall --> FinalResponse["Final Response"]
ReturnDirect --> End(["End"])
FinalResponse --> End
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:141-429](file://AI_Agent_With _DirectAPI.ipynb#L141-L429)

### RAG Pipeline Flow

The RAG pipeline loads documents, chunks text, creates embeddings, saves the vector store, and then answers questions by retrieving relevant chunks and generating context-aware responses.

```mermaid
flowchart TD
Docs["Documents in docs/"] --> Load["Load Documents"]
Load --> Chunk["Token-Based Chunking"]
Chunk --> Embed["Create Embeddings"]
Embed --> Save["Save JSON Vector Store"]
Save --> Query["User Question"]
Query --> EmbedQuery["Embed Question"]
EmbedQuery --> Similarity["Cosine Similarity Search"]
Similarity --> Context["Assemble Context"]
Context --> Generate["Generate Answer"]
Generate --> Answer["Context-Aware Response"]
```

**Diagram sources**
- [VectorStore_v2.py:397-433](file://VectorStore_v2.py#L397-L433)
- [querykb_v2.py:226-324](file://querykb_v2.py#L226-L324)

## Troubleshooting Guide

### Function Calling Errors

Some free models have limited or no function calling support. If you encounter errors:

- Try switching to a different model such as `google/gemini-2.5-flash` or `openai/gpt-oss-20b:free`
- Check the error message for specific guidance
- The native notebook includes error handling for models with limited function calling support

### Vector Store Creation Issues

- Ensure your OpenRouter or OpenAI API key is valid
- Check that documents in the `docs/` folder are readable
- Verify file formats are supported for the notebook you are using
- The native implementation supports PDF, DOCX, Excel, TXT, and JSON files
- The LangChain notebook primarily uses PDFs through `PyPDFLoader`

### LangChain Import Errors

- Run `pip install -r requirements.txt` to install all LangChain packages
- The LangChain notebook also includes an install cell you can uncomment and run

### API Key Issues

- Ensure your `.env` file is in the project root
- Check that variable names match exactly: `OPENROUTER_API_KEY` and `OPENAI_API_KEY`
- Verify API keys are valid and not expired
- Some notebook cells reference `OPENROUTER_ETIIAC_API_KEY`; make sure your environment variable name matches what the code expects

### Local Model Issues

- Make sure GGUF model files are placed in `local_llm_models/`
- Confirm the model path in Part 2 of the local notebook points to the correct file
- The first run of the embedding model downloads it from Hugging Face, so an internet connection is needed initially
- After download, the model is saved locally and later runs load from disk

### Permission and Path Issues

- Ensure the `vectorstore/` directory exists or can be created
- Avoid keeping generated JSON files open in other programs during save operations
- Run notebooks from the project root so relative paths resolve correctly

**Section sources**
- [README.md:438-473](file://README.md#L438-L473)
- [VectorStore_v2.py:394-396](file://VectorStore_v2.py#L394-L396)
- [querykb_v2.py:74-83](file://querykb_v2.py#L74-L83)

## Conclusion

This getting started guide covered installation, environment setup, API key configuration, Jupyter usage, and quick start instructions for all three main notebooks. You now know when to use each approach:

- Use the native API notebook to learn how HTTP requests, function calling, and RAG work under the hood
- Use the LangChain notebook to explore LangChain abstractions, LCEL chains, agents, and FAISS
- Use the local LLM notebook to run GGUF models and local embeddings without hosted API costs

Start with the native notebook, experiment with different models and chunk sizes, add your own documents to `docs/`, and compare the outputs across implementations. The supporting modules `VectorStore_v2.py` and `querykb_v2.py` provide reusable components for building your own RAG systems.