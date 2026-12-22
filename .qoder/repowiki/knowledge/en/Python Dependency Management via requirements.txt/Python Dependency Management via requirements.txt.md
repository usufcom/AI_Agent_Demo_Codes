---
kind: dependency_management
name: Python Dependency Management via requirements.txt
category: dependency_management
scope:
    - '**'
source_files:
    - requirements.txt
    - env.example
---

## System / Approach

This is a Python demo project that manages third-party dependencies exclusively through a single flat `requirements.txt` file at the repository root. There is no `pyproject.toml`, `setup.py`, `Pipfile`, Poetry, Conda environment file, or vendored `site-packages`. No lockfile (e.g. `requirements.lock`, `poetry.lock`) is present — versions are pinned with minimum-version constraints (`>=`) rather than exact pins.

## Key Files

- `requirements.txt` — the sole dependency manifest. It declares ~18 top-level packages grouped by purpose with inline comments: environment variables (`python-dotenv`), HTTP/API clients (`requests`, `openai`), numerical/vector math (`numpy`), tokenization (`tiktoken`), document parsing (`PyPDF2`, `python-docx`, `openpyxl`, `xlrd`), LangChain ecosystem (`langchain`, `langchain-core`, `langchain-openrouter`, `langchain-community`, `langchain-text-splitters`, `langchain-openai`), local inference (`llama-cpp-python`, `sentence-transformers`), and vector storage (`faiss-cpu`, `pypdf`).
- `env.example` — documents required environment variables (`OPENROUTER_API_KEY`) consumed at runtime; copied to `.env` by users.
- `.gitignore` — excludes `__pycache__/` and other generated artifacts; no exclusion for virtual environments or lockfiles because none exist.

## Architecture & Conventions

- **Single-file manifest**: All dependencies live in one `requirements.txt`; there is no per-package or per-environment split.
- **Minimum-version pinning**: Every entry uses `>=X.Y.Z` (e.g. `langchain>=0.3.0`, `faiss-cpu>=1.7.4`). This allows pip to resolve the latest compatible version at install time rather than freezing a specific build.
- **Grouped by functional area**: Comments separate concerns (environment, HTTP, OpenAI, numerical, tokenization, PDF/Word/Excel processing, LangChain, local GGUF inference, embeddings, vector store). This makes the manifest self-documenting but does not affect resolution.
- **No private registry or proxy configuration**: The manifest contains no `-r` extras, no `--index-url`, no `pip.conf`, and no `PYPI_MIRROR` settings — all packages are expected from the default PyPI.
- **Runtime secrets via env vars**: API keys (e.g. `OPENROUTER_API_KEY`) are supplied through an `.env` file loaded via `python-dotenv`, not baked into code or manifests.
- **Local model assets are checked in as files**, not installed as packages: GGUF models (`qwen2.5-0.5b-instruct-q4_k_m.gguf`, `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`) and SentenceTransformer model directories under `local_llm_models/` are committed directly alongside the code, so they bypass pip entirely.

## Conventions & Constraints Observed

- Dependencies are declared only in `requirements.txt`; no other package manager metadata exists in the repo.
- Version constraints are expressed as lower bounds (`>=`), not exact pins — reproducibility depends on the resolver state at install time.
- No lockfile is tracked, so builds are not deterministic across machines without an external pinning step.
- No private PyPI index, mirror, or authentication is configured; all packages come from the public default index.
- Environment-specific configuration is kept out of source control via `env.example` + `.env` pattern, while the actual `.env` is gitignored.