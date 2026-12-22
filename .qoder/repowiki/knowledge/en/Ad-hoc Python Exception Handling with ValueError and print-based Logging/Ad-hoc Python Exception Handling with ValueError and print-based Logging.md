---
kind: error_handling
name: Ad-hoc Python Exception Handling with ValueError and print-based Logging
category: error_handling
scope:
    - '**'
source_files:
    - VectorStore_v2.py
    - querykb_v2.py
    - AI_Agent_With _DirectAPI.ipynb
    - AI_Agent_with_Langchain.ipynb
    - AI_Agent_With_LocalLLM.ipynb
---

## What system/approach is used

The repository has no dedicated error-handling framework, custom exception hierarchy, or centralized logging module. Error handling is entirely ad-hoc Python: built-in exceptions (`ValueError`, `PermissionError`, `FileNotFoundError`) are raised directly, network failures are surfaced via `requests.Response.raise_for_status()`, and I/O problems are caught with broad `except Exception` / `except PermissionError` blocks that fall back to `print()` statements. There is no `logging` module usage in the project's own code (only third-party libraries such as LangChain/LangGraph/OpenRouter emit their own logs).

## Key files and packages

- `VectorStore_v2.py` — defines `VectorStore`; raises `ValueError` for missing/unsupported API keys and provider values; catches per-file load failures with a blanket `except Exception` and prints a warning; catches `PermissionError` when saving the JSON vector store.
- `querykb_v2.py` — defines `RAG`; raises `ValueError` for missing API key, unsupported provider, and when `vector_store` is not loaded before `search()`/`askAI()`; uses `response.raise_for_status()` on OpenRouter HTTP calls.
- `AI_Agent_With _DirectAPI.ipynb` — notebooks use `try/except Exception` around LLM calls and return `f"Error: {str(e)}"` strings instead of raising; also print raw `response.status_code` and `response.text` on failure.
- `AI_Agent_with_Langchain.ipynb` — contains a `raise ValueError("Set OPENROUTER_ETIIAC_API_KEY in your .env file before running this notebook.")` guard; notebook output includes a `TemporaryError` stack trace from the OpenRouter SDK retry layer.
- `AI_Agent_With_LocalLLM.ipynb` — similar pattern of `try/except` around local model calls.

## Architecture and conventions

1. **Validation errors raise `ValueError`.** Configuration mistakes (missing `OPENAI_API_KEY`/`OPENROUTER_API_KEY`, unknown `api_provider`, empty `vector_store`) are reported by raising `ValueError` with a human-readable message that often starts with an emoji prefix (e.g. `"❌ Vectorstore not loaded."`). This is documented in docstrings via `Raises:` sections in `querykb_v2.py`.

2. **Per-item fault tolerance.** In `VectorStore.load_documents`, each file is wrapped in its own `try/except Exception` block so one bad file does not abort ingestion of the rest; the failure is logged via `print(f"⚠️ Error loading {filename}: {e}")` and processing continues.

3. **Disk-write protection.** `save_vector_store_local` wraps the JSON write in `try/except PermissionError` and prints a user-facing hint about the file being open elsewhere.

4. **HTTP errors propagate upward.** Network calls through `requests.post` call `response.raise_for_status()` (in `_create_embedding` and `askAI`), letting `HTTPError` bubble up to the caller; there is no local retry or fallback logic in these two modules.

5. **Notebook-level suppression.** The Jupyter notebooks wrap LLM invocations in `try/except Exception` and convert errors into string messages like `f"Error: {str(e)}"`, which keeps notebook execution from crashing but hides structured error information.

6. **No `logging` module usage.** All diagnostics go through `print()` with emoji markers (`✅`, `❌`, `⚠️`). No log levels, handlers, or structured log records are defined anywhere in the project.

7. **No custom exception classes, sentinel errors, middleware, or `panic`/`recover` equivalents.** Errors are not wrapped, categorized, or propagated through a shared error type.

## Conventions and constraints observed

- Missing configuration is signaled by raising `ValueError` with an explicit message naming the expected environment variable (e.g. `"API key for {api_provider} not found. Please provide it or set it in your .env file."`).
- Invalid enum-like inputs (`api_provider` not `'openai'`/`'openrouter'`) raise `ValueError` with a message listing the allowed choices.
- Unloaded state is signaled by raising `ValueError("❌ Vectorstore not loaded.")` at the top of `search()` and `askAI()`.
- Per-document parsing failures are swallowed and printed rather than propagated, so `load_documents` returns whatever it could parse.
- File write failures are caught specifically as `PermissionError` and converted into a friendly `print` message.
- HTTP responses are validated with `response.raise_for_status()`; callers are responsible for catching `requests.HTTPError`.
- Notebook cells catch `Exception` broadly and return error text as a string rather than re-raising.

There is no enforced rule beyond what the code itself demonstrates: no linting rule, no base exception class, and no central error handler was found.