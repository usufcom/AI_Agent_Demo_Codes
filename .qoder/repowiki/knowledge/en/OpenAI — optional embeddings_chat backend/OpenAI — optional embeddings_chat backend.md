---
kind: external_dependency
name: OpenAI — optional embeddings/chat backend
slug: openai
category: external_dependency
category_hints:
    - vendor_identity
    - auth_protocol
scope:
    - '**'
---

### Identity & role
- OpenAI is an alternative backend for embeddings (and optionally chat) when not routing through OpenRouter.

### Integration points
- `VectorStore_v2.py` supports `api_provider='openai'` for embedding creation; `querykb_v2.py` can call OpenAI chat completions.

### Auth shape
- Key injected via environment variable `OPENAI_API_KEY` (documented in README troubleshooting section).

### Notes
- Only required if you choose the OpenAI path instead of OpenRouter or the fully-local notebook.