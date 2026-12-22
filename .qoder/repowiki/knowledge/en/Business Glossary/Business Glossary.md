---
kind: business_term
name: Business Glossary
category: business_term
scope:
    - '**'
---

### RAG
- Definition：Retrieval-Augmented Generation — the pattern where a user question is embedded, top-k similar document chunks are retrieved by cosine similarity from a vector store, and those chunks are injected into the prompt so the LLM answers from the project's own documents rather than its training data.
- Aliases：retrieval-augmented generation

### tool calling
- Definition：Function-calling agent behavior where the LLM decides whether to invoke a registered Python function (e.g. `calculate`, `get_current_time`, `text_uppercase`, `text_word_count`), the function executes and returns a result, and the LLM then produces the final answer.
- Aliases：function calling、agent tools

### vector store
- Definition：The persisted embedding index used by the RAG pipeline; this repo ships two independent formats — a custom JSON store (`vectorstore/vector_store.json`) built by `VectorStore_v2.py`, and a FAISS index (`vectorstore/langchain_faiss/`) built by the LangChain notebook.
- Aliases：vector index、FAISS index

### ETIIAC
- Definition：Internal program name whose planning and programme documents (`docs/ETIIAC-2026.pdf`, `Bkk_doc/Programme_ETIIAC_2025_v3.pdf`) serve as sample knowledge-base content for the RAG demos.

### SISMA
- Definition：Internal system/document name whose documentation (`Bkk_doc/SISMA_doc.docx`, `Bkk_doc/SISMA_doc.pdf`) is included as sample knowledge-base content for the RAG demos.

### Clemios SARL
- Definition：Copyright holder of the project, stated in the README license section.
