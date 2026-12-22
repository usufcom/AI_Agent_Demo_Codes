---
kind: external_dependency
name: OpenRouter — hosted LLM / embedding API gateway
slug: openrouter
category: external_dependency
category_hints:
    - vendor_identity
    - auth_protocol
scope:
    - '**'
---

### Identity & role
- OpenRouter (openrouter.ai) is the primary hosted LLM and embedding provider for this demo: chat completions, function-calling tool schemas, and text embeddings.

### Integration points
- Native notebook (`AI_Agent_With _DirectAPI.ipynb`) calls the OpenRouter chat-completions endpoint via `requests` and passes an `OPENROUTER_API_KEY` read from `.env`.
- LangChain notebook uses `ChatOpenRouter` from `langchain-openrouter` and reads the same `OPENROUTER_API_KEY` env var.
- `VectorStore_v2.py` and `querykb_v2.py` accept `api_provider='openrouter'` to route both embedding and chat calls through OpenRouter; default embedding model is `openai/text-embedding-3-small`, default chat model is `google/gemini-2.5-flash`.

### Auth shape
- Key injected via environment variable `OPENROUTER_API_KEY` (see `env.example`); never hard-coded.

### Notes
- Verify exact request/response shapes against the official OpenRouter docs when adapting the native notebook.