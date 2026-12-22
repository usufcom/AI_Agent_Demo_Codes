---
kind: configuration_system
name: dotenv-based API Key Configuration for OpenAI/OpenRouter
category: configuration_system
scope:
    - '**'
source_files:
    - env.example
    - requirements.txt
    - VectorStore_v2.py
    - querykb_v2.py
---

## What system/approach is used

The project uses a minimal, ad-hoc configuration approach centered on `python-dotenv` (`load_dotenv`) to load secrets from an `.env` file. There is no centralized config module, no YAML/TOML/JSON config files, and no feature-flag framework. Secrets (API keys) are the only runtime configuration; all other behavior is wired through constructor arguments or hardcoded defaults.

## Key files and packages

- `env.example` — template documenting the required environment variables.
- `requirements.txt` — declares `python-dotenv>=1.0.0` as the env-loading dependency.
- `VectorStore_v2.py` — loads `.env`, reads `OPENAI_API_KEY` / `OPENROUTER_API_KEY`, instantiates the `OpenAI` client accordingly.
- `querykb_v2.py` — mirrors the same pattern in the RAG query class.

## Architecture and conventions

### Secret loading flow

Both `VectorStore.__init__` and `RAG.__init__` follow the same shape:

1. If a local embedder is not supplied, call `load_dotenv()`.
2. If `api_key` was not passed explicitly, read it from the environment based on `api_provider`:
   - `api_provider == 'openai'` → `os.getenv("OPENAI_API_KEY")`
   - `api_provider == 'openrouter'` → `os.getenv("OPENROUTER_API_KEY")`
3. If the key is still missing, raise `ValueError(f"API key for {api_provider} not found. Please provide it or set it in your .env file.")`.
4. Build the `OpenAI` client: either with just `api_key`, or with `base_url="https://openrouter.ai/api/v1"` plus the key.

This logic is duplicated verbatim in both modules rather than shared.

### Provider selection

Provider choice is a string parameter (`api_provider: str = 'openrouter'`) accepted by constructors. The value is validated against a small whitelist (`'openai'` / `'openrouter'`); anything else raises `ValueError("Unsupported API provider. Choose 'openai' or 'openrouter'.")`. This is the closest thing to a typed config schema in the repo.

### Non-secret configuration

All non-secret settings are passed as constructor parameters with defaults:

- `VectorStore`: `api_provider`, `api_key`, `embedding_model` (default `"openai/text-embedding-3-small"`), `chunk_size` (1000), `chunk_overlap` (200), `batch_size` (16).
- `RAG`: `vector_store_path`, `api_provider`, `api_key`, `embedding_model`, `chat_model` (default `"google/gemini-2.5-flash"`), plus optional `local_embedder` / `local_llm`.

There is no config file that overrides these defaults at startup; callers must pass them explicitly.

### Local vs. remote mode

Configuration is effectively binary: if `local_embedder` (and optionally `local_llm`) is provided, the `.env` loading path is skipped entirely and no API key is required. Otherwise the `.env` + `api_provider` path is mandatory.

### Hardcoded endpoints

OpenRouter endpoints are embedded directly in code rather than read from config:
- Embeddings: `https://openrouter.ai/api/v1/embeddings`
- Chat completions: `https://openrouter.ai/api/v1/chat/completions`

These are also present in `querykb_v2.py` where `requests.post` is used directly instead of the `OpenAI` SDK.

### Vector store persistence

Vector stores themselves are persisted as JSON files under `vectorstore/` (`vector_store.json`, `local_vector_store.json`, `langchain_faiss/index.faiss`, etc.). These are data artifacts, not application configuration.

## Conventions and constraints

- **Convention**: API keys live in `.env` and are named `OPENAI_API_KEY` and `OPENROUTER_API_KEY`, as documented in `env.example` and consumed via `os.getenv`.
- **Convention**: When using the OpenAI SDK, the OpenRouter base URL is always set to `https://openrouter.ai/api/v1`; when using raw `requests`, the full endpoint URL is hard-coded.
- **Constraint**: If `api_provider` is neither `'openai'` nor `'openrouter'`, initialization raises `ValueError("Unsupported API provider...")` — this is enforced at construction time in both classes.
- **Constraint**: If no `api_key` is supplied and no matching env var exists, initialization raises `ValueError(...)` naming the expected env var — enforced in both `VectorStore` and `RAG`.
- **Constraint**: `.env` is loaded lazily inside `__init__` only when a local embedder is not provided; calling `load_dotenv()` multiple times is harmless but redundant.
- **Constraint**: Model names are plain strings with no validation beyond the provider check; e.g., `embedding_model.startswith("intfloat/multilingual-e5")` is used as a heuristic to prepend `"passage: "` / `"query: "` prefixes for the E5 model family.
- **No layered config**: there is no precedence between env vars, files, CLI args, or defaults beyond the explicit constructor argument overriding the env lookup.